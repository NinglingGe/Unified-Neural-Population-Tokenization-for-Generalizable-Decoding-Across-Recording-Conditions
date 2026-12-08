import torch

class EMAModel:
    """
    Exponential Moving Average of model parameters.
    Maintains a moving average of model weights for better generalization.
    """
    def __init__(self, model, decay=0.9999, device=None):
        self.decay = decay
        self.device = device if device is not None else torch.device('cpu')
        
        # Create EMA parameter storage
        self.shadow_params = {}
        self.collected_params = {}
        
        # Initialize EMA parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow_params[name] = param.data.clone().to(self.device)
    
    def update(self, model):
        """Update EMA parameters"""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow_params
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow_params[name]
                self.shadow_params[name] = new_average.clone()
    
    def apply_shadow(self, model):
        """Apply EMA parameters to model (for evaluation)"""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow_params
                self.collected_params[name] = param.data.clone()
                param.data.copy_(self.shadow_params[name])

    def restore(self, model):
        """Restore original parameters"""
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.collected_params
                param.data.copy_(self.collected_params[name])
        self.collected_params = {}

