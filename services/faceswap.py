import math
import subprocess

from pathlib import Path

import cv2

from fastapi import HTTPException

from apps.maitrx.runtime.insightface_runtime import (
    InsightFaceRuntime,
)


class FaceSwapService:

    @classmethod
    def swap_image_on_clip(
        cls,
        runtime: InsightFaceRuntime,
        source_image_path: Path,
        target_clip_path: Path,
        output_path: Path,
        face_index: int = 0,
    ) -> Path:

        source_image = cv2.imread(
            str(source_image_path)
        )

        if source_image is None:

            raise HTTPException(
                status_code=400,
                detail="Source image unreadable.",
            )

        runtime.ensure_loaded()

        source_faces = runtime.app_face.get(
            source_image
        )

        if not source_faces:

            raise HTTPException(
                status_code=400,
                detail="No face found in source image.",
            )

        source_face = source_faces[0]

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        raw_output_path = output_path.with_name(
            f"{output_path.stem}_raw.mp4"
        )

        cap = cv2.VideoCapture(
            str(target_clip_path)
        )

        writer = None

        try:

            if not cap.isOpened():

                raise HTTPException(
                    status_code=400,
                    detail="Target video unreadable.",
                )

            fps = cap.get(cv2.CAP_PROP_FPS)

            if not math.isfinite(fps) or fps <= 0:
                fps = 25.0

            width = int(
                cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            )

            height = int(
                cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )

            if width <= 0 or height <= 0:

                raise HTTPException(
                    status_code=400,
                    detail="Invalid video dimensions.",
                )

            writer = cv2.VideoWriter(
                str(raw_output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )

            if not writer.isOpened():

                raise RuntimeError(
                    "Unable to create video writer."
                )

            frame_count = 0

            while True:

                ok, frame = cap.read()

                if not ok:
                    break

                target_faces = runtime.app_face.get(
                    frame
                )

                if (
                    target_faces
                    and face_index < len(target_faces)
                ):

                    target_face = target_faces[
                        face_index
                    ]

                    frame = runtime.swapper.get(
                        frame,
                        target_face,
                        source_face,
                        paste_back=True,
                    )

                writer.write(frame)

                frame_count += 1

            if frame_count == 0:

                raise HTTPException(
                    status_code=400,
                    detail="No readable video frames.",
                )

        finally:

            cap.release()

            if writer is not None:
                writer.release()

        try:

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(raw_output_path),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ],
                check=True,
            )

        finally:

            raw_output_path.unlink(
                missing_ok=True
            )

        return output_path