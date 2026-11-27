# pico-faces conditional diffusion on Arm Ethos-U85

**Interactive, fully on-device face generation on microcontroller-class
hardware.** This example runs [pico-faces](https://github.com/cpldcpu/pico-faces),
a compact latent rectified-flow diffusion transformer (DiT) and convolutional
decoder, on the Arm Ethos-U85 NPU in the Alif Ensemble E8. It produces
128 x 128 RGB faces locally, without sending an inference request to a cloud
service.

[![Conditional diffusion running on the Alif Ensemble E8 DevKit](https://developer.arm.com/cfs-file/__key/telligent-evolution-videotranscoding-securefilestorage/communityserver-blogs-components-weblogfiles-00-00-00-38-23/7127.IMG_5F00_0414.mov.jpg)](https://developer.arm.com/cfs-file/__key/telligent-evolution-videotranscoding-securefilestorage/communityserver-blogs-components-weblogfiles-00-00-00-38-23/7127.IMG_5F00_0414.mov.mp4)

*Conditional-diffusion demo on the Alif Ensemble E8 DevKit. Select conditional
or unconditional generation; in conditional mode, choose gender and expression,
then generate the face on the device. Click the image to play the video.*

The project starts with PyTorch checkpoints, exports two methods into one
ExecuTorch program, and delegates every learned layer of both methods to the
Ethos-U85. The high-performance Cortex-M55 generates the initial noise and
controls the sampling loop, while the NPU repeatedly evaluates the DiT and
decodes the final latent into pixels. The finished image is displayed on the
board and can also be sent to a host over UART.

This is the companion implementation for Arm's
[Generative AI Comes to Embedded](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/generative-ai-comes-to-embedded-powered-by-arm-ethos-u-npu)
article. For a guided, end-to-end walkthrough, see the
[Arm Learning Path](https://learn.arm.com/learning-paths/embedded-and-microcontrollers/generate-faces-alif-e8/).

## What this demonstrates

- **Embedded generative AI:** a diffusion-based image generator running on a
  resource-constrained device rather than a GPU or cloud service.
- **Controllable output:** unconditional generation or four conditional
  classes formed from female/male and neutral/smiling attributes.
- **Full NPU delegation:** the exported `dit_step` transformer and `decode`
  network each form one Ethos-U backend delegate; the Cortex-M55 retains only
  the application-level sampler and classifier-free-guidance calculation.
- **A repeatable deployment flow:** CMSIS-Toolbox describes the selected
  hardware, `create_ai_layer.py` quantizes and exports the model, and the
  toolbox integrates the generated AI layer into the firmware.
- **Hardware and simulation targets:** the same CMSIS solution supports the
  Alif Ensemble E8 DevKit, the Ensemble E8 AI/ML AppKit, and the Corstone-320
  FVP through target-type selection.

## How face generation works

```mermaid
flowchart LR
    A[Seeded noise<br/>8 x 16 x 16 latent] --> B[Cortex-M55<br/>sampling loop]
    B -->|latent + condition| C[Ethos-U85<br/>dit_step]
    C -->|predicted velocity| B
    B -->|final latent| D[Ethos-U85<br/>decode]
    D --> E[128 x 128 RGB face<br/>LCD or UART]
```

1. The Cortex-M55 creates a reproducible `8 x 16 x 16` noise tensor from a
   seed. Working with 2,048 latent values instead of 49,152 RGB values keeps
   the repeated transformer passes small.
2. For each guided diffusion step, `dit_step` runs twice on Ethos-U85: once
   with the selected class and once with the unconditional class.
3. The Cortex-M55 blends those predictions using classifier-free guidance and
   updates the latent. The reference configuration repeats this for four
   steps, resulting in eight transformer calls.
4. `decode` runs once on Ethos-U85 and expands the final latent into a
   128 x 128 RGB image.

The model exposes the following classes:

| Class | Generation mode | Attributes |
|------:|-----------------|------------|
| `0` | Conditional | Female, neutral |
| `1` | Conditional | Female, smiling |
| `2` | Conditional | Male, neutral |
| `3` | Conditional | Male, smiling |
| `4` | Unconditional | No selected attributes |

The DevKit touchscreen presents these choices directly. Conditioning reuses
the same transformer and decoder; it does not load a separate network or
require retraining.

## Reference result

Arm's published reference run uses the smaller `m3_long_cfg` model on the
Alif Ensemble E8 DevKit at 400 MHz:

| Measurement | Result |
|-------------|--------|
| Model size | About 1.7 million parameters |
| Sampling | 4 guided steps, 8 `dit_step` calls |
| Transformer time | About 68 ms |
| Decoder time | About 3 ms |
| Total generation time | About 78 ms |

These figures describe that reference configuration, not a guaranteed result
for every export or model variant. This repository now defaults to the larger,
higher-quality `m3_decD_deep_full` variant. Its DevKit build has been checked,
but the reference hardware timings above are for `m3_long_cfg`; the larger
default does not fit the AppKit's smaller application MRAM region.

## Supported targets

| Target-type | Platform | Interaction and output |
|-------------|----------|------------------------|
| `DevKit-E8` | Alif Ensemble E8 DevKit, Cortex-M55 HP + Ethos-U85 | Touchscreen controls, LCD, UART, J-Link |
| `AppKit-E8` | Alif Ensemble E8 AI/ML AppKit, Cortex-M55 HP + Ethos-U85 | LCD, UART, J-Link; use the smaller model variant |
| `SSE-320-U85` | Corstone-320 FVP, Cortex-M85 + Ethos-U85 | Terminal output and `out/fvp_image.bin` |

The rest of this README is the hackathon guide from an empty development
machine to a running debug session. For model internals, export details, the
command-line flow, and result validation, see
[documentation/example.md](documentation/example.md).

## 1. Host tools

1. Install [VS Code](https://code.visualstudio.com/).
2. Install the extensions **Keil Studio Pack** (`Arm.keil-studio-pack`, which
   brings the CMSIS Solution extension 1.72.0 or newer with CMSIS-Toolbox
   2.15) and **Python** (`ms-python.python`). Sign in with an
   Arm account when Keil Studio asks; the free Keil MDK Community license is
   enough.
3. Nothing else by hand: when you open the project, the Arm Tools Environment
   Manager offers to install the tools pinned in `vcpkg-configuration.json`
   (CMSIS-Toolbox, Arm Compiler 6, GCC, CMake, Ninja, and on Linux and
   Windows the Corstone-320 FVP; macOS runs it in Docker, see step 6). Accept.
4. Optional: the **CMSIS Developer Assistant** extension lets an AI agent
   (Claude Code or GitHub Copilot Chat) build, flash and debug the board
   through an MCP server. Install it, install one of the agents, run
   **CMSIS Developer Assistant: Configure Agents and Skills** from the command
   palette and pick at least the `cmsis-debug-live` and `cmsis-help` skills.

## 2. Alif and SEGGER tools (board only)

1. **Alif SETOOLS** V1.110.00 or later (V1.112.00 is current) from the
   [Alif software and tools page](https://alifsemi.com/support/software-tools/ensemble/)
   (login required). Unpack it; on Linux and macOS make the tools executable
   and install the Python packages its README lists. Add the root directory
   (the one with `app-gen-toc` and `app-write-mram`) to your VS Code user
   settings:

   ```json
   "alif.setools.root": "/absolute/path/to/setools"
   ```

2. **SEGGER J-Link Software** V8.42 or later from
   [segger.com](https://www.segger.com/downloads/jlink/). The board has an
   on-board J-Link.

## 3. Board

- Connect a USB cable to **PRG USB** (USB-C in the corner of the DevKit,
  Micro-USB on the AppKit). It powers the board and carries the J-Link and a
  USB-to-UART bridge. Leave the other USB device connector unconnected.
- DevKit: jumpers at their defaults, **JP5 on 1-2**, **JP7 on 3-4**. Never
  move jumpers with power applied.
- **SW4** (on both boards) selects what the UART bridge is connected to:

  | SW4 | Connected to | Used for |
  |-----|--------------|----------|
  | `SEUART` (default) | Secure Enclave UART | SETOOLS (step 5) |
  | `UART2` (AppKit only, middle position) | Application UART2 | Not used here |
  | `UART4` | Application UART4, 115200 8N1 | The example's console (step 6) |

- With the board attached, run these once: in the SETOOLS directory
  `updateSystemPackage -d` (SW4 on `SEUART`; picks the serial port, checks the
  system firmware, offers to make the E8 the default target: answer yes), and
  J-Link Commander (`JLinkExe`, `JLink.exe` on Windows), which updates the
  on-board J-Link firmware and installs its serial-port drivers.

## 4. Project

```bash
git clone https://github.com/Arm-Examples/picofaces-conditional-diffusion.git
cd picofaces-conditional-diffusion
```

Open the folder in VS Code and accept the tool activation and the pack
installation (`PyTorch::ExecuTorch`, `AlifSemiconductor::Ensemble`, CMSIS).
In the CMSIS view open **Manage Solution**, choose the target-type
of your board, **DevKit-E8** or **AppKit-E8** (**SSE-320-U85** for the FVP),
and click **Apply**.

The model data is generated rather than committed, so a fresh checkout
needs Python once before the first build:

1. **Terminal > Run Task > Setup Python virtual environment** (several GB of
   PyTorch, takes a while; the **(uv)** variant of the task uses uv and can
   download the Python version it asks for). It also downloads the
   pico-faces checkpoints (about 60 MB, checked by SHA-256) into
   `model/pico_faces/`.
2. **Terminal > Run Task > Create AI layer** exports the model for the NPU
   and writes `ai_layer/` (a few minutes). It reads
   `cmsis-executorch.cbuild-mlops.yml`, which the CMSIS Solution extension
   writes when it loads the solution (click **Build** once if the file is
   missing). Run the task again after changing `model/model.py`.

The default variant is now `m3_decD_deep_full`. Its exported program is
4,454,368 bytes. The DevKit-E8 HP image now starts at `0x80000000`, using the
lower MRAM formerly reserved for HE. The AC6 load image is 4,750,736 bytes
against a 5,701,632-byte HP MRAM region, leaving 950,896 bytes free. The
DevKit boot-table entry and debug stub are relocated to match. The AppKit-E8
still starts at `0x80200000`; its smaller MRAM region cannot hold this default
model. The successful console transcript below is from the smaller
`m3_long_cfg` variant; the full model has only been checked by building.

## 5. Prepare the board once

The Secure Enclave boots the M55 cores from a table of contents in MRAM; the
debugger needs that table to point at a debug stub.

1. SW4 to **SEUART**, PRG USB attached.
2. **Terminal > Run Task > Alif: Install M55_HP debug stubs (DevKit-E8, single core configuration)**,
   or the **(AppKit-E8, ...)** task for the AppKit. Choose COM port
   discovery (`-d`) the first time; SETOOLS remembers the port. The task
   selects the board's part in SETOOLS (`tools-config -p 'E8
   (AE822FA0E5597LS0) ...' -r A0` for the DevKit, `AE822FA0E5597BS0` for the
   AppKit: the part goes into the table of contents,
   and the Secure Enclave does not boot a table built for another part),
   copies the configuration and stub from `.alif/` into the SETOOLS tree and
   runs `app-gen-toc` and `app-write-mram`. If `app-write-mram` reports a
   different revision of the board, answer `y`: only the part number decides
   whether the table boots.
3. SW4 to **UART4**.

Repeat this after another project has reprogrammed the table.

## 6. Build, run, debug

1. With SW4 on **UART4**, open the **Serial Monitor** panel on the PRG USB
   port, 115200 baud.
2. In the CMSIS view click **Build**, then **Debug** (or **Run**). Keil Studio
   starts the J-Link GDB server over SWD, loads the image into MRAM and stops
   at `main`; continue with F5. On the DevKit, the console identifies the
   exported program and its two methods, then waits for a touchscreen choice:

   ```text
   Ethos-U version info:
       Arch:       v2.0.0
       MACs/cc:    256
       Cmd stream: v1
   ExecuTorch pico-faces (m3_decD_deep_full, a16w8/a8w8): <size> byte program
   Methods:
     dit_step  2 input(s), 1 output(s), <size> planned byte(s)
     decode    1 input(s), 1 output(s), <size> planned byte(s)
   Display: 480x800 RGB888 panel started
   Interactive: send "G <seed> [k_steps] [class] [w]" (viewer/view_serial.py) or "I"
   Touch: select a generation mode
   ```

   The exact program and planned-buffer sizes depend on the selected model and
   export. On the AppKit and FVP, which do not use the DevKit touchscreen UI,
   the application instead generates the fixed boot image and prints its
   method timings, NPU counters, CRC, ASCII preview, and `Test_result: PASS`.
3. On the DevKit touchscreen, select **Conditional** or **Unconditional**. For
   conditional generation, also select **Male** or **Female** and **Neutral**
   or **Smiling**. Tap **Generate**; the face appears on the LCD and the next
   seed, class, guidance strength, and generation time are reported on the
   console.
4. Or request faces from the host with pico-faces' viewer (close the Serial
   Monitor first, the viewer needs the port; in a clone of
   [pico-faces](https://github.com/cpldcpu/pico-faces),
   `pip install pyserial pillow`):

   ```bash
   python viewer/view_serial.py --port /dev/tty.usbmodemXXXX --seed 3 --steps 4 --class 1 --cfg 4 --show
   ```

   Classes are 0 (female, neutral), 1 (female, smiling), 2 (male, neutral),
   3 (male, smiling) and 4 (unconditional); `--cfg` is the guidance strength
   (0 = plain), `--steps` 8, 4, 2 or 1.
5. Set a breakpoint after `generate()` in `src/app_main.cpp` and inspect the
   timings in `tm`, or ask the CMSIS Developer Assistant to do it: "Build for
   the DevKit-E8, load it, break after the first generate() and show me the
   NPU cycles per method."

**FVP instead of the board:** choose the **SSE-320-U85** target-type and click
**Run** or **Debug**; the boot-demo output appears in the terminal (a run takes
a few minutes), and the image lands in `out/fvp_image.bin`.
`python3 model/verify_export.py --compare out/fvp_image.bin <reference.png>`
compares it with the host's rendering of the same seed (see
[documentation/example.md](documentation/example.md)). On macOS, where Arm
ships no FVP build, the FVP runs in Docker: set `model:` in the csolution's
SSE-320-U85 target-set to `${workspaceFolder}/.vscode/fvp.sh`, copy
`.vscode/launch.json.mac` to `.vscode/launch.json`, and keep Docker Desktop
running (the first run builds the image, about 100 MB).

## 7. If something does not work

- **J-Link connects but never stops at `main`:** either the table of contents
  does not point at the debug stub or was built for another part, which the
  Secure Enclave skips (repeat step 5), or the image cannot boot.
  Look before reprogramming: in the debugger, read the vector table at
  `0x80000000` on DevKit-E8 (`0x80200000` on AppKit-E8) and the fault registers
  (CFSR/HFSR); a PC of `0xEFFFFFFE` is a
  lockup at reset, which an image linked to run from ITCM produces when the
  code that copies it there is itself in ITCM.
- **Debug hangs at "Connecting":** the target-set was switched to
  `protocol: jtag`. Keep SWD: the generated load task blocks on JLinkExe's
  JTAG-chain prompt, and the device stays in SWD mode after any SWD use
  until it is power-cycled.
- **No console output:** SW4 is still on `SEUART`, or the port was opened
  before the switch was moved. Set `UART4` and reopen the port.
- **Every SETOOLS tool prints `Revision is invalid!`:** SETOOLS stores the
  selected part and revision in `utils/global-cfg.db`, and a
  `tools-config -p` without `-r` (another project switching to an E7, for
  example) keeps a revision the new part does not have. From then on even
  `tools-config` refuses to run. The stub tasks of step 5 write their
  board's part and revision into that file before they call `tools-config`,
  so they recover by themselves; for SETOOLS commands of your own, set
  `"Part#"` to `"E8 (AE822FA0E5597LS0) - 5.5 MRAM / 9.75 SRAM"` (DevKit) or
  `"E8 (AE822FA0E5597BS0) - 5.5 MRAM / 9.75 SRAM"` (AppKit) and `"Revision"`
  to `"A0"` there.
- **`app-write-mram` gets no answer:** press reset while it waits, check SW4
  is on `SEUART`, close any terminal holding the port.
- **The build stops at `model_pte_data.inc is missing`:** the model data is
  not committed; run the tasks **Setup Python virtual environment** and
  **Create AI layer** (step 4).
- **"`.venv` does not exist" or "`model/pico_faces/...` is missing":** run the
  task **Setup Python virtual environment** first; it creates the
  environment and downloads the checkpoints.
- `.vscode/launch.json` is generated by the extension for the target-types
  and is not committed; after **Apply** it has a J-Link entry for the
  DevKit-E8 or the AppKit-E8. That is expected.

## Read on

- [documentation/example.md](documentation/example.md): the example, the
  command-line flow, how the model is generated.
- [board/DevKit-E8/README.md](board/DevKit-E8/README.md): the board layer,
  memory map and RTE configuration.
- [board/AppKit-E8/README.md](board/AppKit-E8/README.md): the AppKit-E8
  layer and what differs from the DevKit.
- [documentation/mlops-flow.md](documentation/mlops-flow.md): the `mlops:`
  node and `*.cbuild-mlops.yml` in detail.
- [documentation/pack-provenance.md](documentation/pack-provenance.md): where
  the `PyTorch::ExecuTorch` pack comes from and how to move to a new version.
