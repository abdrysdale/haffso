#! /usr/bin/env sh

container_name="haffso"
container_tag="latest"
data_dir="/data"
port="8888:8888"

root_cmd="doas"

args="${@}"

while [ -n "${1}" ]
do
case "${1}" in
--build) 
	docker build -t ${container_name}:${container_tag} . &&\
	${root_cmd} singularity build ${container_name}.sif \
	docker-daemon://${container_name}:${container_tag}
	exit;;
--lab)
    docker run -it -v "$(pwd)":/app -v ${data_dir}:/data -p ${port} ${container_name} \
		jupyter lab --ip 0.0.0.0 --no-browser --allow-root
	exit;;
--shell)
	singularity shell --bind "$(pwd)":/app --bind "${data_dir}":/data --nv ${container_name}.sif
esac
shift
done

singularity exec --bind "$(pwd)":/app --bind "${data_dir}":/data --nv ${container_name}.sif ${args}
