FROM ros:jazzy

RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-ros-gz ros-jazzy-cv-bridge ros-jazzy-vision-msgs \
    ros-jazzy-rviz2 ros-jazzy-rqt-image-view \
    ros-jazzy-teleop-twist-keyboard \
    python3-pip python3-venv libgl1 \
    && rm -rf /var/lib/apt/lists/*

# numpy<2 keeps cv_bridge working
RUN python3 -m venv --system-site-packages /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir "numpy<2" ultralytics
RUN /opt/venv/bin/pip install --no-cache-dir "lap>=0.5.12"
ENV PYTHONPATH=/opt/venv/lib/python3.12/site-packages

WORKDIR /ws
CMD ["bash"]
