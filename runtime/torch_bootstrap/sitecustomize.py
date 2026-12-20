"""Worker-only engineering bootstrap; frozen inference still uses one CPU thread."""
import os,sys

if os.path.basename(sys.argv[0])=='coldcaller_runtime.py':
    try:
        import torch
        assert torch.get_num_threads()==1,'Worker requires OMP/MKL threads=1 before torch import'
        original=torch.set_num_threads
        def set_num_threads(count):
            assert count==1,'Frozen worker single-thread contract'
            if torch.get_num_threads()!=count:original(count)
            assert torch.get_num_threads()==1
        torch.set_num_threads=set_num_threads
        assert len(os.listdir('/proc/self/task'))==1
    except BaseException as error:
        sys.stderr.write('Fatal single-thread bootstrap: '+repr(error)+'\n')
        os._exit(78)
