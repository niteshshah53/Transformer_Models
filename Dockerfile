FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

WORKDIR /app

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update
RUN apt-get install -y git libgl1-mesa-glx libglib2.0-0 build-essential

COPY . .

RUN pip install -r requirements.txt

CMD ["bash"]
