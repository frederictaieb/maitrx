import os
import platform

import psutil
import torch


class ResourceManager:

    @staticmethod
    def to_mb(value: int | float) -> float:

        return round(
            value / 1024**2,
            2,
        )

    def get_ram_status(self) -> dict:

        memory = psutil.virtual_memory()

        process = psutil.Process(
            os.getpid()
        )

        return {
            "total_mb": self.to_mb(
                memory.total
            ),
            "available_mb": self.to_mb(
                memory.available
            ),
            "used_mb": self.to_mb(
                memory.total - memory.available
            ),
            "percent": memory.percent,
            "maitrx_process_mb": self.to_mb(
                process.memory_info().rss
            ),
        }

    def get_cuda_status(self) -> dict:

        devices = []

        for index in range(
            torch.cuda.device_count()
        ):

            free, total = torch.cuda.mem_get_info(
                index
            )

            devices.append(
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(
                        index
                    ),
                    "total_mb": self.to_mb(
                        total
                    ),
                    "free_mb": self.to_mb(
                        free
                    ),
                    "used_mb": self.to_mb(
                        total - free
                    ),
                    "pytorch_allocated_mb": self.to_mb(
                        torch.cuda.memory_allocated(
                            index
                        )
                    ),
                    "pytorch_reserved_mb": self.to_mb(
                        torch.cuda.memory_reserved(
                            index
                        )
                    ),
                }
            )

        return {
            "backend": "cuda",
            "available": True,
            "unified_memory": False,
            "devices": devices,
        }

    def get_mps_status(self) -> dict:

        return {
            "backend": "mps",
            "available": True,
            "unified_memory": True,
            "pytorch_allocated_mb": self.to_mb(
                torch.mps.current_allocated_memory()
            ),
            "pytorch_driver_allocated_mb": self.to_mb(
                torch.mps.driver_allocated_memory()
            ),
            "recommended_max_memory_mb": self.to_mb(
                torch.mps.recommended_max_memory()
            ),
        }

    def get_gpu_status(self) -> dict:

        if torch.cuda.is_available():

            return self.get_cuda_status()

        if torch.backends.mps.is_available():

            return self.get_mps_status()

        return {
            "backend": "cpu",
            "available": False,
        }

    def get_status(self) -> dict:

        return {
            "system": {
                "os": platform.system(),
                "architecture": platform.machine(),
                "pid": os.getpid(),
                "cpu_count": psutil.cpu_count(),
            },
            "ram": self.get_ram_status(),
            "gpu": self.get_gpu_status(),
        }


resource_manager = ResourceManager()