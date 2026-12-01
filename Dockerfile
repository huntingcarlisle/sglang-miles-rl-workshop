FROM radixark/miles@sha256:c5e9ebe1dbb02faa094cf5036b57c4f3aadac9a53992f4d143823a6c20fb377c AS fetched
COPY runtime /dli/task
COPY environment /opt/workshop-env
COPY ui-layer /build-locks
COPY build-support /build-support
RUN /opt/sglang/bin/python3 -B /build-support/fetch_build_inputs.py wheels
RUN /opt/sglang/bin/python3 /dli/task/tools/assets.py download --root /dli/task/.cache/assets
RUN /opt/sglang/bin/python3 /dli/task/tools/assets.py download --root /dli/task/.cache/connector-assets --lock /dli/task/ops/connector-assets.json

# Assemble the course in a shallow stage before adding it to the Miles image.
FROM scratch AS workshop-files
COPY --from=fetched /dli/task /dli/task
COPY --from=fetched /opt/workshop-env /opt/workshop-env
COPY --from=fetched /transfer-wheelhouse /transfer-wheelhouse
COPY --from=fetched /ui-wheels /tmp/ui-wheels
COPY ui-layer /tmp/build-locks
COPY build-support /build-support
COPY entrypoint.sh /entrypoint.sh
COPY configs /dli/task/configs
COPY [0-9][0-9]_*.ipynb /dli/task/lessons/
COPY LICENSE /usr/share/doc/miles-workshop/LICENSE
COPY licenses /usr/share/doc/miles-workshop/licenses
COPY THIRD_PARTY.md /usr/share/doc/miles-workshop/THIRD_PARTY.md
FROM radixark/miles@sha256:c5e9ebe1dbb02faa094cf5036b57c4f3aadac9a53992f4d143823a6c20fb377c AS runtime
COPY --from=workshop-files / /
RUN /opt/sglang/bin/python3 -m pip install --no-cache-dir --no-index --find-links=/tmp/ui-wheels --require-hashes -r /tmp/build-locks/requirements-missing-ui.lock --constraint /tmp/build-locks/base-constraints.txt \
    && rm -rf /tmp/ui-wheels /tmp/build-locks
ENV WORKSHOP_ROOT=/dli/task WORKSHOP_DEDICATED_CONTAINER=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_USE_SGL_FA3_KERNEL=1 WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0 PYTHONDONTWRITEBYTECODE=1
ENV JUPYTER_CONFIG_PATH=/opt/workshop-jupyter
ENV PYTHONPATH=/dli/task:/opt/workshop-env:/opt/workshop-env/vendor/code_golf_v1:/root/miles/examples/experimental/verifiers:/root/miles:/root/Megatron-LM UV_CACHE_DIR=/transfer-uv-cache UV_PYTHON=/opt/sglang/bin/python3 UV_PYTHON_DOWNLOADS=never UV_OFFLINE=1
ENV CUDNN_HOME=/opt/sglang/lib/python3.12/site-packages/nvidia/cudnn NVRTC_HOME=/opt/sglang/lib/python3.12/site-packages/nvidia/cu13 CURAND_HOME=/opt/sglang/lib/python3.12/site-packages/nvidia/cu13
ENV LD_LIBRARY_PATH=/opt/sglang/lib/python3.12/site-packages/nvidia/cudnn/lib:/opt/sglang/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH}
RUN /opt/sglang/bin/python3 /dli/task/tools/prepare_data.py --assets /dli/task/.cache/assets --output /dli/task/.cache/data-final --all-eval
RUN /opt/sglang/bin/python3 -B /dli/task/tools/install_runtime.py
WORKDIR /dli/task
EXPOSE 8888
ENTRYPOINT ["/bin/bash", "/entrypoint.sh"]
