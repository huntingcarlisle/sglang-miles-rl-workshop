# Configure the workshop Launchable

Use a Brev VM with repository checkout and a host startup command. The host runs Docker Compose to start JupyterLab and an nginx proxy. The fields in `launchable-spec.json` are a setup worksheet for the publisher. After publication, pin the full SHA of the reviewed commit in the Brev template.

| Setting | Value |
|---|---|
| Repository | https://github.com/huntingcarlisle/sglang-miles-rl-workshop (pin the published commit). |
| Hardware | 1 × H100 80 GB, Linux/amd64, NVIDIA Container Toolkit, Docker with Compose v2, Python 3.9+, Git, and a provider option with Stop |
| Host capacity | 16 vCPUs, about 196 GiB RAM. A 250 GiB disk was used in rehearsal. The Docker filesystem peaked at 233.4 GiB used, including an 89.2 GiB starting footprint with an earlier failed build cache. The successful build and runs added up to 144.2 GiB above that baseline. Leave headroom for retries and saved work. |
| Checkout directory | `/home/ubuntu/workspace/sglang-miles-rl-workshop` on the host, owned by the user who opens the host terminal |
| Host setup | With the repository checked out at the selected commit, run `cd /home/ubuntu/workspace/sglang-miles-rl-workshop && ./launch.sh up > startup.log 2>&1` |
| Application | Host port 8080 serves nginx, which forwards Jupyter HTTP and WebSocket traffic to the lab container on 8888. Use the Brev authenticated connection or SSH port forwarding. |
| Browser | Open `/lab` and paste the per-instance token. Jupyter also accepts `/lab?token=<per-instance-token>`. Keep the shared Launchable URL free of tokens. |
| Shutdown | Manual Brev Stop. The project configures no idle timer. |

**Images.** The default recipe builds the lab image on the host from the repository Dockerfile. It pulls public, digest-pinned Miles and nginx images and downloads the pinned public models, data, and Python packages. The repository does not require a separate published lab image in this mode. The first build may take substantial time. The Miles base alone is about 24 GB compressed for amd64.

For a faster workshop launch, an organizer may build this Dockerfile once for linux/amd64 and set `lab_image` in `release.json` to the resulting `registry/repository@sha256:…` reference. Attendees must be able to pull that image on a fresh account. Use an anonymously pullable public image for this setup. Keep the pinned proxy image accessible too. Check the redistribution notices before distributing an image with bundled models or datasets.
