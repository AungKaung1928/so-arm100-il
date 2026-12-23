"""Prints what draws the camera image (MUJOCO_GL selects the backend); fails if nothing can."""
from multiseed import gl_renderer

print(gl_renderer())
