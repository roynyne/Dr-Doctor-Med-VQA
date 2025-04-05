import torch
print(torch.__version__) # What PyTorch version?
print(torch.cuda.is_available()) # <<< MOST IMPORTANT: Does this print True or False?
print(torch.version.cuda) # What CUDA version was PyTorch built for?
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA not available")
exit()