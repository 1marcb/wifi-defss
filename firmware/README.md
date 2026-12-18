# firmware/ — ESP32 C code (Phase 4)

Empty until Phase 4 (textbook Chapter 18). This is where ESP-IDF C lives: the CSI
callback, MAC filtering, packet-rate control and output format.

Reminder from Chapter 8: two separate ESP32 boards do **not** share a clock, so
conjugate multiplication and the CSI ratio cannot combine them coherently.

Do not buy boards until the Phase 1 exit gate (`docs/checkpoints/exit_gate.md`) passes.
