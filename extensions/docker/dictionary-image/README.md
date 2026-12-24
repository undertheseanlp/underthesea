# Dictionary Image

Explore and label the [Underthesea Vietnamese Dictionary (UVD)](../../datasets/DI_Vietnamese-UVD) with [Label Studio](https://labelstud.io).

# Usage

```
docker run -p 8080:8080 -v uvd:/label-studio/data ghcr.io/undertheseanlp/underthesea/dictionary:0.0.1
```

Open http://localhost:8080 and log in as `default_user@localhost`. The password is generated at the first start, and printed in the logs of the container (`Generated password: ...`).

To choose the account yourself, add these options at the first start

```
-e LABEL_STUDIO_USERNAME=me@example.com -e LABEL_STUDIO_PASSWORD=...
```

The first start takes a minute or two, because it creates the project `UVD` with all entries of the dictionary. Next starts keep the data in the volume `uvd`. Without `-v`, annotations are lost when the container is removed.

# Labeling

Each task is a word with one part of speech. The part of speech and the definitions are filled in from the dictionary, annotators edit them and choose a verdict

* `correct`: nothing to change
* `fixed`: the part of speech or the definitions were edited
* `remove`: the entry should not be in the dictionary

To explore the dictionary, use *Filters* on the columns `word`, `tag` and `entry`. To get the annotations, use *Export*. They are not written back to `data.yaml`.

# Steps to build docker

Build from the root of the repository

```
docker build -f extensions/docker/dictionary-image/Dockerfile -t dictionary .
```

**Note**: Push a change of `VERSION` to branch `main` will trigger `docker-dictionary` actions, which publish the image with that version.
