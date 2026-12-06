# Helios all-in-one runtime image: ROCm 10.2.0 (gfx1151) + XDNA2 NPU (XRT 2.25).
# Works as GPU-only when /dev/accel/accel0 and HELIOS_NPU_MODELS are omitted, or full GPU+NPU when enabled.
# Build:
#   docker build -t helios:main .

FROM rocm/dev-ubuntu-24.04:10.2.0-full AS runtime

ENV DEBIAN_FRONTEND=noninteractive

# Install AMD XRT 2.25 NPU2 userspace runtime + dev headers + xrt-smi from Lemonade Ubuntu 24.04 PPA
# so the host OS remains clean and only /dev/accel/accel0 is passed into the container.
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates curl gnupg git python3 python3-venv python3-pip ffmpeg zlib1g-dev \
    && add-apt-repository -y ppa:lemonade-team/stable \
    && apt-get update \
    && apt-get install -y --no-install-recommends libxrt-npu2 libxrt-dev libxrt-utils-npu uuid-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/helios
COPY Makefile ./
COPY src ./src
COPY npu_kernels ./npu_kernels

# Build Helios with full GPU + embedded XRT NPU + zlib support enabled
RUN make -j USE_XRT=1

EXPOSE 8096
ENTRYPOINT ["/opt/helios/helios"]
CMD ["--serve", "--host", "0.0.0.0", "--port", "8096", "--ctx", "262144", "--alias", "helios"]
