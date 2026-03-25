FROM nvidia/cuda:11.7.1-devel-ubuntu22.04

# 2. 필수 시스템 도구 및 Miniconda 설치
ENV PATH="/opt/conda/bin:${PATH}"
RUN apt-get update && apt-get install -y \
    build-essential \
    wget \
    git \
    && wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh \
    && bash miniconda.sh -b -p /opt/conda \
    && rm miniconda.sh \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

WORKDIR /app

# 3. 환경 설정 파일 복사 및 생성
COPY environment.yml .
# 주의: environment.yml에서 pyg-lib, torch-scatter 등 PyG 관련 pip 항목은 지워주세요!
RUN conda env create -f environment.yml && conda clean -afy

# 4. PyG 패키지 설치 (CUDA 11.7 버전에 정확히 매칭)
# -n ACActive 옵션으로 생성하신 환경에 정확히 꽂아넣습니다.
RUN conda run -n ACActive pip install --no-cache-dir \
    pyg-lib==0.4.0+pt113cu117 \
    torch-scatter==2.1.0+pt113cu117 \
    torch-sparse==0.6.16+pt113cu117 \
    torch-cluster==1.6.0+pt113cu117 \
    torch-spline-conv==1.2.1+pt113cu117 \
    -f https://data.pyg.org/whl/torch-1.13.0+cu117.html

COPY . /workspace

# 5. 환경 변수 설정 (컨테이너 실행 시 바로 환경이 잡히도록 함)
ENV CONDA_DEFAULT_ENV=ACActive
ENV PATH="/opt/conda/envs/ACActive/bin:${PATH}"

WORKDIR /workspace
CMD ["/bin/bash"]