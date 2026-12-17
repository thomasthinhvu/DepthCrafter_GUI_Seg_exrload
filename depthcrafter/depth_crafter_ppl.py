import inspect
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import torch
from diffusers.pipelines.stable_video_diffusion.pipeline_stable_video_diffusion import (
    StableVideoDiffusionPipeline,
    StableVideoDiffusionPipelineOutput,
    _resize_with_antialiasing,
    retrieve_timesteps,
)
from diffusers.utils import logging
from diffusers.utils.torch_utils import randn_tensor

from depthcrafter.device_utils import cuda_empty_cache, cuda_synchronize, make_timing_event
from depthcrafter.progress import report_denoise_step

logger = logging.get_logger(__name__)


class DepthCrafterPipeline(StableVideoDiffusionPipeline):
    """
    Pipeline for DepthCrafter.
    """

    @torch.inference_mode()
    def encode_video(
        self,
        video: torch.Tensor,
        chunk_size: int = 14,
    ) -> torch.Tensor:
        """
        Encode video into image embeddings.

        Args:
            video (torch.Tensor): Input video tensor [b, c, h, w] in range [-1, 1].
            chunk_size (int): Chunk size for encoding.

        Returns:
            torch.Tensor: Image embeddings in shape [b, 1024].
        """
        video_224 = _resize_with_antialiasing(video.float(), (224, 224))
        video_224 = (video_224 + 1.0) / 2.0  # [-1, 1] -> [0, 1]

        embeddings = []
        for i in range(0, video_224.shape[0], chunk_size):
            tmp = self.feature_extractor(
                images=video_224[i : i + chunk_size],
                do_normalize=True,
                do_center_crop=False,
                do_resize=False,
                do_rescale=False,
                return_tensors="pt",
            ).pixel_values.to(video.device, dtype=video.dtype)
            embeddings.append(self.image_encoder(tmp).image_embeds)  # [b, 1024]

        embeddings = torch.cat(embeddings, dim=0)  # [t, 1024]
        return embeddings

    @torch.inference_mode()
    def encode_vae_video(
        self,
        video: torch.Tensor,
        chunk_size: int = 14,
    ) -> torch.Tensor:
        """
        Encode video into VAE latents.

        Args:
            video (torch.Tensor): Input video tensor [b, c, h, w] in range [-1, 1].
            chunk_size (int): Chunk size for encoding.

        Returns:
            torch.Tensor: VAE latents in shape [b, c, h, w].
        """
        video_latents = []
        for i in range(0, video.shape[0], chunk_size):
            video_latents.append(
                self.vae.encode(video[i : i + chunk_size]).latent_dist.mode()
            )
        video_latents = torch.cat(video_latents, dim=0)
        return video_latents

    @torch.inference_mode()
    def decode_latents(
        self,
        latents: torch.Tensor,
        num_frames: int,
        decode_chunk_size: int = 14,
    ) -> torch.Tensor:
        """
        Decode the whole clip from VAE latents, one chunk at a time.

        Replaces the diffusers version, which decoded every frame on the device and only then
        cast the full clip to float32 there. Here each decoded chunk moves to CPU RAM right
        away, so VRAM holds one chunk of decoded frames at a time.

        Args:
            latents (torch.Tensor): Latents in shape [b, t, c, h, w].
            num_frames (int): Number of frames in the clip.
            decode_chunk_size (int): Number of frames decoded per VAE call.

        Returns:
            torch.Tensor: Frames in shape [b, c, t, h, w], float32, on the CPU.
        """
        latents = latents.flatten(0, 1)  # [b*t, c, h, w]
        latents = 1 / self.vae.config.scaling_factor * latents

        accepts_num_frames = "num_frames" in set(
            inspect.signature(self.vae.forward).parameters.keys()
        )

        total = latents.shape[0]
        frames = None
        for i in range(0, total, decode_chunk_size):
            chunk = latents[i : i + decode_chunk_size]
            decode_kwargs = {"num_frames": chunk.shape[0]} if accepts_num_frames else {}
            decoded = self.vae.decode(chunk, **decode_kwargs).sample.float().cpu()
            if frames is None:
                frames = torch.empty((total, *decoded.shape[1:]), dtype=torch.float32)
            frames[i : i + decoded.shape[0]] = decoded
            del decoded

        # [b*t, c, h, w] -> [b, c, t, h, w]
        frames = frames.reshape(-1, num_frames, *frames.shape[1:]).permute(0, 2, 1, 3, 4)
        return frames

    @staticmethod
    def check_inputs(video: Union[torch.Tensor, np.ndarray], height: int, width: int):
        """
        Check input validity.

        Args:
            video (Union[torch.Tensor, np.ndarray]): Input video.
            height (int): Height of the video.
            width (int): Width of the video.

        Raises:
            ValueError: If inputs are invalid.
        """
        if not isinstance(video, torch.Tensor) and not isinstance(video, np.ndarray):
            raise ValueError(
                f"Expected `video` to be a `torch.Tensor` or `np.ndarray`, but got a {type(video)}"
            )

        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(
                f"`height` and `width` have to be divisible by 8 but are {height} and {width}."
            )

    @torch.no_grad()
    def __call__(
        self,
        video: Union[np.ndarray, torch.Tensor],
        height: int = 576,
        width: int = 1024,
        num_inference_steps: int = 25,
        guidance_scale: float = 1.0,
        window_size: Optional[int] = 110,
        noise_aug_strength: float = 0.02,
        decode_chunk_size: Optional[int] = 4,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        output_type: Optional[str] = "pil",
        callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
        callback_on_step_end_tensor_inputs: Optional[List[str]] = None,
        return_dict: bool = True,
        overlap: int = 25,
        track_time: bool = False,
    ):
        """
        Run the pipeline for depth estimation.

        Args:
            video (Union[np.ndarray, torch.Tensor]):
                Input video. Shape [t, h, w, c] if np.ndarray or [t, c, h, w] if torch.Tensor, in range [0, 1].
            height (int): Height of the output.
            width (int): Width of the output.
            num_inference_steps (int): Number of denoising steps.
            guidance_scale (float): Guidance scale.
            window_size (Optional[int]): Sliding window processing size.
            noise_aug_strength (float): Strength of noise augmentation.
            decode_chunk_size (Optional[int]): Chunk size for decoding.
            generator (Optional[Union[torch.Generator, List[torch.Generator]]]): Random number generator.
            latents (Optional[torch.FloatTensor]): Pre-generated latents.
            output_type (Optional[str]): Output type ("pil", "np", "latent").
            callback_on_step_end (Optional[Callable[[int, int, Dict], None]]): Callback function.
            callback_on_step_end_tensor_inputs (List[str]): Inputs for the callback.
            return_dict (bool): Whether to return a dictionary.
            overlap (int): Overlap between windows.
            track_time (bool): Whether to track execution time.

        Returns:
            Union[StableVideoDiffusionPipelineOutput, torch.Tensor]: Output of the pipeline.
        """
        # 0. Default height and width to unet
        if callback_on_step_end_tensor_inputs is None:
            callback_on_step_end_tensor_inputs = ["latents"]
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor
        num_frames = video.shape[0]
        decode_chunk_size = decode_chunk_size if decode_chunk_size is not None else 8
        if num_frames <= window_size:
            window_size = num_frames
            overlap = 0
        stride = window_size - overlap

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(video, height, width)

        # 2. Define call parameters
        batch_size = 1
        device = self._execution_device
        # here `guidance_scale` is defined analog to the guidance weight `w` of equation (2)
        # of the Imagen paper: https://arxiv.org/pdf/2205.11487.pdf . `guidance_scale = 1`
        # corresponds to doing no classifier free guidance.
        self._guidance_scale = guidance_scale

        # 3. Prepare the input video. The whole clip stays in CPU RAM; only one chunk at a
        # time is moved to the device and mapped to [-1, 1]. VRAM therefore does not grow
        # with the clip length, and the per-frame math is the same as the old full-clip copy.
        if isinstance(video, np.ndarray):
            video = torch.from_numpy(video.transpose(0, 3, 1, 2))
        else:
            assert isinstance(video, torch.Tensor)
        video = video.cpu()
        chunk_len = decode_chunk_size

        def load_chunk(start: int, end: int) -> torch.Tensor:
            # [0,1] -> [-1,1] on the device, in [chunk, c, h, w]
            return video[start:end].to(device=device, dtype=self.dtype) * 2.0 - 1.0

        if track_time:
            start_event = make_timing_event()
            encode_event = make_timing_event()
            denoise_event = make_timing_event()
            decode_event = make_timing_event()
            start_event.record()

        embedding_chunks = []
        for start in range(0, num_frames, chunk_len):
            embedding_chunks.append(
                self.encode_video(load_chunk(start, start + chunk_len), chunk_size=chunk_len)
            )
        video_embeddings = torch.cat(embedding_chunks, dim=0).unsqueeze(0)  # [1, t, 1024]
        del embedding_chunks
        cuda_empty_cache()

        # 4. Encode input video using VAE, chunk by chunk, with the noise augmentation applied per chunk
        # pdb.set_trace()
        needs_upcasting = (
            self.vae.dtype == torch.float16 and self.vae.config.force_upcast
        )
        if needs_upcasting:
            self.vae.to(dtype=torch.float32)

        latent_chunks = []
        for start in range(0, num_frames, chunk_len):
            chunk = load_chunk(start, start + chunk_len)  # in [chunk, c, h, w]
            noise = randn_tensor(
                chunk.shape, generator=generator, device=device, dtype=chunk.dtype
            )
            chunk = chunk + noise_aug_strength * noise
            latent_chunks.append(
                self.encode_vae_video(chunk.to(self.vae.dtype), chunk_size=chunk_len)
            )
            del chunk, noise
        video_latents = torch.cat(latent_chunks, dim=0).unsqueeze(0)  # [1, t, c, h, w]
        del latent_chunks

        if track_time:
            encode_event.record()
            cuda_synchronize()
            elapsed_time_ms = start_event.elapsed_time(encode_event)
            print(f"Elapsed time for encoding video: {elapsed_time_ms} ms")

        cuda_empty_cache()

        # cast back to fp16 if needed
        if needs_upcasting:
            self.vae.to(dtype=torch.float16)

        # 5. Get Added Time IDs
        added_time_ids = self._get_add_time_ids(
            7,
            127,
            noise_aug_strength,
            video_embeddings.dtype,
            batch_size,
            1,
            False,
        )  # [1 or 2, 3]
        added_time_ids = added_time_ids.to(device)

        # 6. Prepare timesteps
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler, num_inference_steps, device, None, None
        )
        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        self._num_timesteps = len(timesteps)

        # Total denoising steps over all sliding windows, for the GUI progress bar.
        # Same window positions as the while loop below.
        window_stride = max(window_size - overlap, 1)
        num_windows = len(range(0, max(num_frames - overlap, 0), window_stride))
        total_denoise_steps = num_windows * len(timesteps)
        denoise_steps_done = 0

        # 7. Prepare latent variables
        num_channels_latents = self.unet.config.in_channels
        latents_init = self.prepare_latents(
            batch_size,
            window_size,
            num_channels_latents,
            height,
            width,
            video_embeddings.dtype,
            device,
            generator,
            latents,
        )  # [1, t, c, h, w]
        latents_all = None

        idx_start = 0
        if overlap > 0:
            weights = torch.linspace(0, 1, overlap, device=device)
            weights = weights.view(1, overlap, 1, 1, 1)
        else:
            weights = None

        cuda_empty_cache()

        # inference strategy for long videos
        # two main strategies: 1. noise init from previous frame, 2. segments stitching
        while idx_start < num_frames - overlap:
            idx_end = min(idx_start + window_size, num_frames)
            self.scheduler.set_timesteps(num_inference_steps, device=device)

            # 9. Denoising loop
            latents = latents_init[:, : idx_end - idx_start].clone()
            latents_init = torch.cat(
                [latents_init[:, -overlap:], latents_init[:, :stride]], dim=1
            )

            video_latents_current = video_latents[:, idx_start:idx_end]
            video_embeddings_current = video_embeddings[:, idx_start:idx_end]

            with self.progress_bar(total=num_inference_steps) as progress_bar:
                for i, t in enumerate(timesteps):
                    if latents_all is not None and i == 0:
                        latents[:, :overlap] = (
                            latents_all[:, -overlap:]
                            + latents[:, :overlap]
                            / self.scheduler.init_noise_sigma
                            * self.scheduler.sigmas[i]
                        )

                    latent_model_input = latents  # [1, t, c, h, w]
                    latent_model_input = self.scheduler.scale_model_input(
                        latent_model_input, t
                    )  # [1, t, c, h, w]
                    latent_model_input = torch.cat(
                        [latent_model_input, video_latents_current], dim=2
                    )
                    noise_pred = self.unet(
                        latent_model_input,
                        t,
                        encoder_hidden_states=video_embeddings_current,
                        added_time_ids=added_time_ids,
                        return_dict=False,
                    )[0]
                    # perform guidance
                    if self.do_classifier_free_guidance:
                        latent_model_input = latents
                        latent_model_input = self.scheduler.scale_model_input(
                            latent_model_input, t
                        )
                        latent_model_input = torch.cat(
                            [latent_model_input, torch.zeros_like(latent_model_input)],
                            dim=2,
                        )
                        noise_pred_uncond = self.unet(
                            latent_model_input,
                            t,
                            encoder_hidden_states=torch.zeros_like(
                                video_embeddings_current
                            ),
                            added_time_ids=added_time_ids,
                            return_dict=False,
                        )[0]

                        noise_pred = noise_pred_uncond + self.guidance_scale * (
                            noise_pred - noise_pred_uncond
                        )
                    latents = self.scheduler.step(noise_pred, t, latents).prev_sample

                    if callback_on_step_end is not None:
                        callback_kwargs = {}
                        for k in callback_on_step_end_tensor_inputs:
                            callback_kwargs[k] = locals()[k]
                        callback_outputs = callback_on_step_end(
                            self, i, t, callback_kwargs
                        )

                        latents = callback_outputs.pop("latents", latents)

                    if i == len(timesteps) - 1 or (
                        (i + 1) > num_warmup_steps
                        and (i + 1) % self.scheduler.order == 0
                    ):
                        progress_bar.update()

                    denoise_steps_done += 1
                    report_denoise_step(denoise_steps_done, total_denoise_steps)

            if latents_all is None:
                latents_all = latents.clone()
            else:
                assert weights is not None
                # latents_all[:, -overlap:] = (
                #     latents[:, :overlap] + latents_all[:, -overlap:]
                # ) / 2.0
                latents_all[:, -overlap:] = latents[
                    :, :overlap
                ] * weights + latents_all[:, -overlap:] * (1 - weights)
                latents_all = torch.cat([latents_all, latents[:, overlap:]], dim=1)

            idx_start += stride

        if track_time:
            denoise_event.record()
            cuda_synchronize()
            elapsed_time_ms = encode_event.elapsed_time(denoise_event)
            print(f"Elapsed time for denoising video: {elapsed_time_ms} ms")

        if not output_type == "latent":
            # cast back to fp16 if needed
            if needs_upcasting:
                self.vae.to(dtype=torch.float16)
            frames = self.decode_latents(latents_all, num_frames, decode_chunk_size)

            if track_time:
                decode_event.record()
                cuda_synchronize()
                elapsed_time_ms = denoise_event.elapsed_time(decode_event)
                print(f"Elapsed time for decoding video: {elapsed_time_ms} ms")

            frames = self.video_processor.postprocess_video(
                video=frames, output_type=output_type
            )
        else:
            frames = latents_all

        self.maybe_free_model_hooks()

        if not return_dict:
            return frames

        return StableVideoDiffusionPipelineOutput(frames=frames)
