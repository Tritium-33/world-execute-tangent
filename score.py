"""Frame-accurate clocks for the picture and the end of the recording."""

FPS = 60
MUSIC_FRAMES = 12448
MUSIC_END = MUSIC_FRAMES / FPS
# The last 352 video frames equal 275 complete silent AAC frames at 48 kHz.
FRAME_COUNT = 12800
DURATION = FRAME_COUNT / FPS
