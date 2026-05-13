import numpy as np
import sys
import os
import random
from datetime import datetime
from os.path import isdir, isfile
from ..constants import *
from .helpers import njoin

def qsub(command, pbs_array_data, **kwargs):
    global pbs_array_data_chunks

    cluster = kwargs.get('cluster')
    nstack = kwargs.get('nstack', 1)

    if 'path' in kwargs:
        path = kwargs['path']
        if path and path[-1] != os.sep: path += os.sep
    else:
        path = command.replace(' ', '_') + os.sep
    if 'additional_command' in kwargs:
        additional_command = kwargs['additional_command']
    else:
        additional_command = ''
    if kwargs.get('pass_path', False):
        post_command = path if kwargs['pass_path'] == True else kwargs['pass_path']
    else:
        post_command = ''
    # Create output folder.
    date_str = datetime.today().strftime('%Y-%m-%d')
    job_dir = f"{date_str}_out"
    if not isdir(njoin(path,job_dir)): os.makedirs(njoin(path,job_dir))
    # source virtualenv
    if 'source' in kwargs:
        #assert os.path.isfile(kwargs.get('source')), "source for virtualenv incorrect"
        source_exists = 'true'
        source_activate = f"source {kwargs.get('source')}"
    else:
        source_activate = ''
    # conda activate  
    if 'conda' in kwargs:  
        conda_exists = 'true' if 'conda' in kwargs else 'false'
        conda_activate = f"conda activate {kwargs.get('conda')}"
    else:
        conda_activate = ''
    if kwargs.get('local', False):  # Run the subjobs in the current process.
        for pbs_array_args in pbs_array_data:
            str_pbs_array_args = ' '.njoin(map(str, pbs_array_args))
            os.system(f"""bash <<'END'
                cd {kwargs.get('cd', '.')}
                echo "pbs_array_args = {str_pbs_array_args}"
                {command} {str_pbs_array_args} {post_command}
END""")
        return    

    # Distribute subjobs evenly across array chunks.
    pbs_array_data = random.sample(pbs_array_data, len(pbs_array_data))
    # Submit array job.
    print(f"Submitting {len(pbs_array_data)} subjobs")

    # ---------- begin{PHYSICSX} ---------- for bash shell
    if cluster == 'PHYSICS':
        MAX_SUBJOBS = 1000
        # PBS array jobs are limited to 1000 subjobs by default
        pbs_array_data_chunks = [pbs_array_data[x:x+MAX_SUBJOBS]
                                for x in range(0, len(pbs_array_data), MAX_SUBJOBS)]
        if len(pbs_array_data_chunks[-1]) == 1:  # array jobs must have length >1
            pbs_array_data_chunks[-1].insert(0, pbs_array_data_chunks[-2].pop())
        for i, pbs_array_data_chunk in enumerate(pbs_array_data_chunks):

            # https://stackoverflow.com/questions/2500436/how-does-cat-eof-work-in-bash
            PBS_SCRIPT = f"""<<'END'
#!/bin/bash
##PBS -N {kwargs.get('N', sys.argv[0] or 'job')}
#PBS -N {kwargs.get('N', 'job')}
##PBS -q {kwargs.get('q','taiji')}
#PBS -V
#PBS -m abe
##PBS -o {path} -e {path}
#PBS -o {path}/{job_dir} -e {path}/{job_dir}
#PBS -l select={kwargs.get('select',1)}:ncpus={kwargs.get('ncpus',1)}:mem={kwargs.get('mem','1GB')}{':ngpus='+str(kwargs['ngpus']) if 'ngpus' in kwargs else ''}
#PBS -l walltime={kwargs.get('walltime','23:59:00')}                       
#PBS -J {MAX_SUBJOBS*i}-{MAX_SUBJOBS*i + len(pbs_array_data_chunk)-1}
args=($(python -c "import sys;print(' '.join(map(str, {pbs_array_data_chunk}[int(sys.argv[1])-{MAX_SUBJOBS*i}])))" $PBS_ARRAY_INDEX))
cd {kwargs.get('cd', '$PBS_O_WORKDIR')}
echo "pbs_array_args = ${{args[*]}}"    
{source_activate}
{conda_activate}                                                     
{command} ${{args[*]}} {additional_command} {post_command}
exit
END"""  
            print(PBS_SCRIPT)
            os.system(f'qsub {PBS_SCRIPT}')

    # ---------- end{PHYSICSX} ----------
    
    # ---------- begin{OTHER} ----------
    # ADD EQUIVALENT FOR OTHER CLUSTERS
    # ---------- end{OTHER} ----------

def job_setup(script_name, kwargss, **kwargs):

    assert isfile(script_name), f"{script_name} does not exist!"

    # cluster
    cluster = kwargs.get('cluster')
    nstack = kwargs.get('nstack', 1)

    # computing resource settings
    ncpus = kwargs.get('ncpus', 1) 
    ngpus = kwargs.get('ngpus', 0)
    select = kwargs.get('select', 1)  # number of nodes    
    walltime = kwargs.get('walltime', '23:59:59')
    mem = kwargs.get('mem', '8GB')            
    email = kwargs.get('email')
    
    pbs_array_data = get_pbs_array_data(kwargss)     
    perm, pbss = job_divider(pbs_array_data, 1) 

    #master_port = 0
    HOST_NODE_ADDR = 0
    commands, script_names, pbs_array_trues, kwargs_qsubs = [], [], [], []
    for idx, pidx in enumerate(perm):
        pbs_array_true = pbss[idx]        
        kwargs_qsub = {"path":        kwargs.get("job_path"),  # acts as PBSout                       
                       "ngpus":       ngpus, 
                       "ncpus":       ncpus, 
                       "select":      select,
                       "walltime":    walltime,
                       "mem":         mem,
                       "nstack":      nstack,
                       "email":       email                       
                       }        

        kwargs_command = kwargs_qsub; del kwargs_command["path"]
        kwargs_command["cluster"] = cluster

        # ----- PHYSICS -----
        if cluster == 'PHYSICS':
            if ngpus >= 1:
                kwargs_qsub["q"] = 'l40s'
            else:
                #kwargs_qsub["q"] = 'yossarian'
                pass

            kwargs_qsub["source"] = PHYSICS_SOURCE 
            kwargs_qsub["conda"] = PHYSICS_CONDA
        # -------------------    
        
        # ----- OTHER -------
        # ADD EQUIVALENT FOR OTHER CLUSTERS
        # -------------------

        command = "python"

        #qsub(f'{command} {script_name}', pbs_array_true, **kwargs_qsub)   
        #print("\n")
        commands.append(command)
        script_names.append(script_name)
        pbs_array_trues.append(pbs_array_true)
        kwargs_qsubs.append(kwargs_qsub)

    assert len(list(set([len(commands), len(script_names), len(pbs_array_trues), len(kwargs_qsubs)]))) == 1, 'len not same'
    return commands, script_names, pbs_array_trues, kwargs_qsubs

def add_common_kwargs(kwargss, common_kwargs):
    for i in range(len(kwargss)):
        for key, value in common_kwargs.items():
            kwargss[i][key] = value
    return kwargss

def get_pbs_array_data(kwargss):
    pbs_array_data = []
    for kwargs in kwargss:
        args_ls = []
        for key, value in kwargs.items():
            args_ls.append(f'--{key}={value}')
        pbs_array_data.append(tuple(args_ls))
    return pbs_array_data

# N is the total number of projects
def job_divider(pbs_array: list, N: int):
    total_jobs = len(pbs_array)
    assert total_jobs >= 2, 'total_jobs does not exceed 1'
    ncores = min(int(np.floor(total_jobs/2)), N)
    pbss = []
    delta = int(round(total_jobs/ncores))
    for idx in range(ncores):
        if idx != ncores - 1:
            pbss.append( pbs_array[idx*delta:(idx+1)*delta] )
        else:
            if len(pbs_array[idx*delta:]) < 2:
                pbss[-1] = pbss[-1] + pbs_array[idx*delta:]
            else:    
                pbss.append( pbs_array[idx*delta:] )   
    ncores = len(pbss)
    perm = list(np.random.choice(N,ncores,replace=False))
    assert len(perm) == len(pbss), "perm length and pbss length not equal!"

    return perm, pbss