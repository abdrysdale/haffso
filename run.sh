#! /usr/bin/env sh

container_name="haffso"
container_tag="latest"
data_dir="/data"
port="8888:8888"

root_cmd="doas"

args="${@}"
run=0

while [ -n "${1}" ]
do
case "${1}" in
-b | --build) 
	run=1
	docker build -t ${container_name}:${container_tag} . &&\
	${root_cmd} singularity build ${container_name}.sif \
	docker-daemon://${container_name}:${container_tag}
	exit;;
-l | --lab)
	run=1
    docker run -it -v "$(pwd)":/app -v ${data_dir}:/data -p ${port} ${container_name} \
		jupyter lab --ip 0.0.0.0 --no-browser --allow-root
	exit;;
-s | --shell)
	run=1
	singularity shell --bind "$(pwd)":/app --bind "${data_dir}":/data --nv ${container_name}.sif;;
-e | --exec)
	run=1
	singularity exec --bind "$(pwd)":/app --bind "${data_dir}":/data --nv ${container_name}.sif \
		"${@:2}";;
-h | --help)
	run=1
	echo "./run.sh [OPTION] [ARGS]"
	echo ""
	echo "This is a simple script for ease of running container commands."
	echo "By default it binds the current directory to /app in the container and the data_dir to"
	echo "/data in the container."
	echo "Additionally, the script exposes the nvidia drivers to the singularity container."
	echo ""
	echo "Options:"
	echo "--build   Builds a docker container and a singularity image from the Dockerfile."
	echo "--lab     Launches a jupyter lab instance using docker on port ${port}."
	echo "--shell   Launches a singularity container binding the current and data directory".
	echo "--exec    Passes ARGS directory to the singularity container."
	echo "--help    Displays this message."
	echo ""
	echo "If no option is specified, runs ARGS with python3."
	echo ""
	echo "Current variables:"
	echo "container_name    ${container_name}"
	echo "container_tag     ${container_tag}"
	echo "data_dir          ${data_dir}"
	echo "port              ${port}"
	echo "root_cmd          ${root_cmd}"
	echo ""
	echo "Variables are intended to be edited to reflect user setup.";;

esac
shift
done

if [ ${run} -eq 0 ]
then
	singularity exec --bind "$(pwd)":/app --bind "${data_dir}":/data --nv ${container_name}.sif \
		python3 ${args}
fi
