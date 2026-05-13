import os
from .general_utils.helpers import njoin

# ----- GENERAL -----
RT = os.path.abspath(os.getcwd())
DROOT = njoin(RT, '.droot')
FIGS_DIR = njoin(DROOT, 'figs_dir')
SCRIPT_DIR = njoin(DROOT, 'submitted_scripts')

if 'headnode' in DROOT:
    CLUSTER = 'PHYSICS'
else: 
    CLUSTER = None
# -------------------

# ----- PHYSICS -----
PHYSICS_SOURCE = '/usr/physics/python/Anaconda3-2022.10/etc/profile.d/conda.sh'
PHYSICS_CONDA = 'rb_env' if 'anly2178' in RT else '~/conda' 
# -------------------

# ----- OTHER -------
# Add any other constants or paths that are specific to your project here.
# -------------------