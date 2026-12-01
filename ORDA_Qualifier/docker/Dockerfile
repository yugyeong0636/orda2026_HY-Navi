FROM ros:jazzy-ros-base@sha256:066420e07f60aa18262f2479981def87ebcfcec42eefb0c0c57c4a46098348ca
ARG ROS_TCP_ENDPOINT_REF=ROS2v0.7.0
RUN apt-get update && apt-get install --no-install-recommends -y \
    git build-essential python3-colcon-common-extensions python3-numpy python3-opencv \
    ros-jazzy-cv-bridge ros-jazzy-rqt-image-view && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/orda_ws/src
RUN git clone --depth 1 --branch ${ROS_TCP_ENDPOINT_REF} \
    https://github.com/Unity-Technologies/ROS-TCP-Endpoint.git ros_tcp_endpoint
COPY ros2_ws/src/orda_interfaces /opt/orda_ws/src/orda_interfaces
COPY ros2_ws/src/orda_runtime /opt/orda_ws/src/orda_runtime
COPY ros2_ws/src/orda_tools /opt/orda_ws/src/orda_tools
WORKDIR /opt/orda_ws
RUN . /opt/ros/jazzy/setup.sh && colcon build
COPY docker/fastdds.xml /opt/orda_ws/fastdds.xml
RUN useradd --uid 10001 --create-home participant
ENV ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp PYTHONDONTWRITEBYTECODE=1
ENV FASTRTPS_DEFAULT_PROFILES_FILE=/opt/orda_ws/fastdds.xml
USER participant
WORKDIR /tmp
