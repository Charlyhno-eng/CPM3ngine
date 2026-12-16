![CPM3ngine badge and wordmark. High-performance CPU-only inference.](docs/assets/cpm3ngine-banner.svg)

# CPM3ngine

CPM3ngine is a lightweight inference engine and terminal chat for Linux machines without a GPU. It runs OpenBMB’s MiniCPM5-15B-A2.5B locally using Atomic Chat’s modified release, converted to GGUF and quantized to Q6_K from the original weights.

[Download MiniCPM5-15B-A2.5B Q6_K GGUF from Atomic Chat on Hugging Face](https://huggingface.co/AtomicChat/MiniCPM5-15B-A2.5B/resolve/main/MiniCPM5-15B-A2.5B-Q6_K.gguf)

## Install from the project directory on Debian, Ubuntu or Linux Mint

```sh
sudo apt update
sudo apt install build-essential cmake git libncurses-dev
cmake -S . -B build
cmake --build build --target CPM3ngine --parallel 4
```

## Run in a terminal

```sh
./build/CPM3ngine
```

Enter `/model` in the chat followed by the local path to your GGUF. CPM3ngine remembers that path for future sessions.

```text
/model /path/to/MiniCPM5-15B-A2.5B-Q6_K.gguf
```
