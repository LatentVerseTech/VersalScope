"""Shared native physics failure classification utilities."""

from __future__ import annotations


def native_failure_lines(lines):
    """Classify unrecoverable native PhysX / Vulkan / CUDA engine log lines."""
    for line_number, line in enumerate(lines, 1):
        lower = line.lower()
        code = None
        if "missing xformstack reset" in lower:
            code = "nested_rigid_body"
        elif "pxgcudadevicememoryallocator failed to allocate memory" in lower:
            code = "physx_gpu_allocation_failed"
        elif "[carb.graphics-vulkan.plugin]" in lower and (
            "out of gpu memory allocating resource" in lower
            or "vkresult: error_out_of_device_memory" in lower
        ):
            code = "renderer_gpu_allocation_failed"
        elif "[carb.graphics-vulkan.plugin]" in lower and (
            "vkresult: error_device_lost" in lower or "gpu crash is detected" in lower
        ):
            code = "renderer_device_lost"
        elif "scene state is corrupted" in lower:
            code = "physx_scene_corrupted"
        elif (
            "non-gpu-compatible convex mesh" in lower
            and "not able to collide with particle system" in lower
        ):
            code = "physx_particle_collision_incompatible"
        elif "[robodojo_physics_corruption]" in lower:
            code = "physx_articulation_corrupted"
        elif "invalid physx transform detected" in lower:
            code = "physx_invalid_transform"
        elif "physx has reported too many errors, simulation has been stopped" in lower:
            code = "physx_simulation_stopped"
        elif "physx error:" in lower and "fail to launch kernel" in lower:
            code = "physx_kernel_launch_failed"
        elif (
            "cuda_error_stream_capture_invalidated" in lower
            or "runtimeerror: cuda error: operation failed due to a previous error during capture" in lower
        ):
            code = "cuda_graph_capture_failed"
        if code:
            return dict(code=code, scope="job", source="client.log", line=line_number)
    return None
