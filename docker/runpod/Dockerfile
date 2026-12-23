# Run image for one predicators experiment on a Runpod CPU Pod.
#
# It holds dependencies only. The launcher (scripts/runpod/launch.py) copies
# the code to the pod at start, so the image has no unpublished code and no
# credentials. Build it with this directory as the context:
#
#   docker build --platform linux/amd64 -t predicators-runpod docker/runpod
#
# It is optional: without --image the launcher starts the public base image
# below and runs setup.sh at boot, which needs no registry.
FROM python:3.10.14-slim-bookworm

COPY requirements.lock entrypoint.sh run_seed.sh setup.sh self_delete.sh \
     /opt/runpod/
RUN bash /opt/runpod/setup.sh

EXPOSE 22
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/runpod/entrypoint.sh"]
