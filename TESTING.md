# Test plan: Stage 1 and Stage 2 on Scissors

Status: proposal. Nothing here has been run. Written 2026-11-27 (PT), revised 2026-11-27 (PT) after a second-tool review.

## Goal

Run Stage 1 (`vec_add`) and Stage 2 (`gemm`, FP16) on the RTX 4070 SUPER in Scissors.
Use a separate Linux system. Do not change today's setup. Do not build a new image.

## Facts that shape the plan

- The program is a normal Linux program. It needs a Linux kernel, the NVIDIA driver (`nvidia.ko`, `nvidia-uvm.ko`, `libcuda.so`) and glibc.
- Today's Scissors boot (Alpine over the network) uses musl. `libcuda.so` does not run on musl. So the Alpine host cannot run these programs. The Alpine host is not changed by this plan.
- No machine we know of has `nvcc` or the CUDA headers. The `flash-gpu` image has only the CUDA runtime. The `nvidia/cuda:13.0.0-devel` image (with `nvcc`) is on Nemo only.
- dory has no `gcc` or `make`, and no sudo to install them. So dory cannot build this code.
- The code has not been compiled by any compiler since it was written (the first compile will happen in the test session). Expect small compile errors. Fix them in the session, then bring the fix back as a branch and PR.
- Known good driver on Scissors today: 595.45.04, open kernel modules.
- A live USB has no persistence. A reboot wipes the driver, `nvcc`, and all results. Do not reboot after you start installing.

## Options

### A. Stock Ubuntu 24.04 desktop live USB (recommended)

- Boot Scissors one time from a USB stick. Nothing is written to Scissors disks.
- Install the driver and `nvcc` in the live session (RAM only). Build and run there.
- After a reboot or power-off, everything in the session is gone. Scissors goes back to its normal boot.
- Needs: one USB stick (8 GB or more), a monitor and keyboard on Scissors, internet on Scissors, and enough RAM for the live desktop plus about 4 GB free on `/` (not verified for Scissors).
- Driver: NVIDIA `.run` installer, exact version 595.45.04. Same version as today's Alpine setup. Block the `nouveau` driver on the first boot (a later reboot would wipe the session).
- `nvcc`: NVIDIA apt repository, packages `cuda-nvcc-13-2` and `cuda-cudart-dev-13-2` (about 400 MB installed, including their CUDA dependencies). These also depend on `gcc` and `make` (`build-essential`).
- Program files: copy a tar file from dory with `scp`, or use a second USB stick.

### B. Reuse a Linux disk or image already on Scissors

- No glibc Linux disk or image on Scissors is known from Infra's notes. The notes show a Windows disk and the Alpine network boot only.
- Do not use the Windows disk. Not recommended. (Checked in notes on dory only. Scissors was not contacted.)

### C. Network-boot a stock distro ISO

- Needs a change on the netboot host and a new boot menu entry. That changes today's setup. Not recommended.

### D. Build elsewhere, run in today's Alpine and container setup

- The GPU container on Scissors is glibc and works today, so it could run the built binaries.
- It still needs `nvcc` somewhere (for example Nemo's devel image), and it needs a change to today's setup. Not recommended for the first test.

## Recommendation

Option A. It is the smallest change, it needs no new image, and it leaves today's setup alone.

## Manual steps for S K (Option A)

Part 1: prepare (on dory and any computer)

1. Download the Ubuntu 24.04 desktop ISO from ubuntu.com. Write it to the USB stick (balenaEtcher or Rufus).
2. On dory, make the program tar file:
   `cd ~/baremetal-cuda-driver-only && git archive --format=tar.gz -o /tmp/bcdo.tar.gz HEAD`
   Use the branch you want to test instead of `HEAD` if needed.

Part 2: boot Scissors from the stick

3. Plug the stick, a monitor and a keyboard into Scissors. Make sure Scissors has a network cable.
4. Power on Scissors. Open the one-time boot menu (key depends on the board, often F12 or F11). Choose the USB stick (UEFI entry). This does not change the normal boot order.
5. At the Ubuntu menu, highlight "Try or Install Ubuntu". Press `e`. On the line that starts with `linux`, add these three words at the end:
   `nomodeset modprobe.blacklist=nouveau nouveau.modeset=0`
   Press F10 to boot. `nomodeset` alone is not enough: it only turns kernel modesetting off, and `nouveau` can still load and hold the GPU. The two `nouveau` words stop that driver from loading on this first boot. Do not use `rdblacklist=nouveau` here; that option is for a different kind of initramfs and this Ubuntu live image ignores it.
6. Choose "Try Ubuntu". Connect to the network. Do not choose Install. Do not open any internal disk. Check Secure Boot:
   `mokutil --sb-state`
   If it is on, power off now (nothing is installed yet), turn Secure Boot off in the BIOS, and start again from step 4. Leave it off until this test is finished. An unsigned NVIDIA module from the `.run` file will not load while Secure Boot is on, and a mid-test reboot would wipe the session.
7. Confirm `nouveau` is not loaded and that the RAM disk has room:
   `lsmod | grep nouveau`
   That command should print nothing. If it prints a line, step 5 did not take effect. Power off and start again from step 4.
   `df -h /` and `free -h`
   The live system runs in RAM. If `/` has less than about 4 GB free, stop. The driver and `nvcc` will not fit safely.

Part 3: install tools and driver (in a terminal in the live session)

8. Get build tools and kernel headers:
   `sudo apt update`
   `sudo apt install -y build-essential linux-headers-$(uname -r) wget`
   If the headers package is not found, try `sudo apt install -y linux-headers-generic` and check that `/lib/modules/$(uname -r)/build` exists. Do not reboot, and do not run `apt full-upgrade`. A reboot boots the same ISO kernel again and wipes this session.
9. Install `nvcc` from the NVIDIA repository:
   `wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb`
   `sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt update`
   `sudo apt install -y cuda-nvcc-13-2 cuda-cudart-dev-13-2`
   Stay on the 13-2 packages (they match driver 595.45.04). Do not install the `cuda` or `cuda-drivers` packages. They pull a different driver.
10. Download the driver and check it:
    `wget https://download.nvidia.com/XFree86/Linux-x86_64/595.45.04/NVIDIA-Linux-x86_64-595.45.04-no-compat32.run`
    `wget https://download.nvidia.com/XFree86/Linux-x86_64/595.45.04/NVIDIA-Linux-x86_64-595.45.04-no-compat32.run.sha256sum`
    `sha256sum -c NVIDIA-Linux-x86_64-595.45.04-no-compat32.run.sha256sum`
    It must print `OK`. If it does not, stop. Do not run the installer.
11. Switch to a text console (Ctrl+Alt+F3) and log in as `ubuntu` (empty password on this live USB). Stop the desktop so the installer is not writing files under a running session:
    `sudo systemctl stop gdm`
    Stay on this text console for the rest of the test. Do not go back to the desktop.
    Install the driver (open kernel modules). DKMS is not needed for this one-shot session:
    `sudo sh NVIDIA-Linux-x86_64-595.45.04-no-compat32.run --kernel-module-type=open --no-x-check`
    If it asks to reboot to disable `nouveau`, say No (step 5 already blocked it; a reboot would wipe this session). If it asks about X configuration or 32-bit libraries, say No. If it offers to sign a key for Secure Boot, stop: Secure Boot is still on; go back to step 6.
12. Check the GPU:
    `nvidia-smi`
    It must show "RTX 4070 SUPER" and driver 595.45.04. If it does not, try `sudo modprobe nvidia nvidia-uvm`, then `nvidia-smi` again. If it still fails, stop. Save `sudo dmesg | grep -i nvrm` (Ubuntu 24.04 needs `sudo` for `dmesg`) and copy that log off the machine with `scp` before you power off.

Part 4: get the code, build, run

13. Copy the tar file from dory (replace `<dory-ip>` with dory's address):
    `scp saratk@<dory-ip>:/tmp/bcdo.tar.gz . && mkdir bcdo && tar -xzf bcdo.tar.gz -C bcdo && cd bcdo`
    (No network path to dory? Put the tar file on a second USB stick, plug it in, and copy from the mount point instead.)
14. Build:
    `make CUDA_HOME=/usr/local/cuda-13.2 driver_only vec_add.cubin gemm gemm_fp16.cubin`
    Those paths are the ones the 13-2 packages install (`nvcc` and `cuda.h`). Skip `gguf_dump`. It is not part of this test.
    If the linker cannot find `-lcuda`, the toolkit only has a stub under `/usr/local/cuda-13.2/lib64/stubs`; the real library comes from the driver, usually in `/usr/lib/x86_64-linux-gnu`. Retry with:
    `LIBRARY_PATH=/usr/lib/x86_64-linux-gnu make CUDA_HOME=/usr/local/cuda-13.2 driver_only vec_add.cubin gemm gemm_fp16.cubin`
15. Run Stage 1:
    `./build/driver_only build/vec_add.cubin`
    Expected: `device 0: NVIDIA GeForce RTX 4070 SUPER, compute capability 8.9` and `vecAdd ... PASS`.
16. Run Stage 2:
    `./build/gemm build/gemm_fp16.cubin 1024 1024 1024 20`
    Expected: `GEMM ... PASS`, then milliseconds per GEMM and TFLOPS (CUDA cores, FP16).
17. Save the results (the second `tee` must append, or it will overwrite Stage 1):
    `./build/driver_only build/vec_add.cubin 2>&1 | tee results.txt`
    `./build/gemm build/gemm_fp16.cubin 1024 1024 1024 20 2>&1 | tee -a results.txt`
    `nvidia-smi >> results.txt`
    Copy them to dory, and copy any edited source files too:
    `scp results.txt saratk@<dory-ip>:/tmp/`
    Do this before you power off. Power-off deletes the live disk.

Part 5: finish

18. Power off Scissors. Remove the stick. If you turned Secure Boot off, you can turn it back on now in the BIOS (after the machine is off, not while this test still needs the driver). Next boot is the normal network boot, as before.

## If it fails

- Stage 1 fails with "no device" or error 999: this is a driver problem, not a code problem. Check `nvidia-smi`, `ls -l /dev/nvidia*`, `lsmod | grep -E 'nvidia|nouveau'`, and `sudo dmesg | grep -i nvrm`. Copy the log off before you power off.
- Stage 1 passes and Stage 2 fails: this is likely a kernel or code problem. Save the full output.
- Compile error in step 14: fix the file in the session, then bring the change back (step 17). Make the fix on a branch and open a PR. Do not merge without review.
- Do not call a stage "working" until steps 15 and 16 print PASS on the real GPU.

## Open points to confirm

- Scissors RAM, Secure Boot state, and the one-time boot menu key. Whether `/` has about 4 GB free in the live session is not known yet.
- Whether Scissors can reach the internet and dory over the network from the live session.
- Whether `linux-headers-$(uname -r)` exists for the kernel on the Ubuntu 24.04 desktop ISO.
- Whether `systemctl stop gdm` is the right service name on that ISO, and whether the live login is `ubuntu` with an empty password.
- The `.run` option `--no-x-check` is a documented installer flag; `--advanced-options` was not run here. `--kernel-module-type=open` is in the 595.45.04 driver README.
- Whether `gcc` finds `-lcuda` in the default path after the driver install was not tested here.
- These were checked from public files, but not installed or run: `cuda-nvcc-13-2` and `cuda-cudart-dev-13-2` exist in NVIDIA's Ubuntu 24.04 repo; `nvcc` is at `/usr/local/cuda-13.2/bin/nvcc`; `cuda.h` is at `/usr/local/cuda-13.2/include/cuda.h`; the keyring and 595.45.04 `.run` / `.sha256sum` URLs return successfully.
