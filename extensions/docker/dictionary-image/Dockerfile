# Build from the root of the repository:
#   docker build -f extensions/docker/dictionary-image/Dockerfile -t dictionary .

# Convert UVD to Label Studio tasks at build time, because parsing the YAML file is slow
FROM --platform=$BUILDPLATFORM python:3.11-slim AS tasks
RUN pip install --no-cache-dir "PyYAML>=6,<7"
COPY extensions/docker/dictionary-image/build_tasks.py /build/
COPY extensions/datasets/DI_Vietnamese-UVD/corpus/data.yaml /build/
RUN python /build/build_tasks.py /build/data.yaml /build/tasks.json

FROM heartexlabs/label-studio:1.23.2
COPY --from=tasks /build/tasks.json /dictionary/
COPY extensions/docker/dictionary-image/label_config.xml \
     extensions/docker/dictionary-image/seed.py \
     extensions/docker/dictionary-image/start.sh \
     /dictionary/
EXPOSE 8080
CMD ["bash", "/dictionary/start.sh"]
