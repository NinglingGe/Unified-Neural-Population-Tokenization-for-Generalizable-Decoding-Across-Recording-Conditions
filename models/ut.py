import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat, reduce
from .neuro_adaptive_projector import NeuroAdaptiveProjector
from .neural_encoder import NeuralEncoder
from .neural_decoder import NeuralDecoder
from .neuro_reconstructor import NeuroReconstructor
from .modules import ResnetBlock1D

class BehaviorVAE(nn.Module):
    """
    Variational Autoencoder for Behavior data.
    Behavior VAE will be much simpler than NeuralVAE:
        - projector: linear layer [behavior_dim -> latent_dim]
        - Encoder: Resnet Blocks (downsampling and attn_block omitted)
        - Decoder: Resnet Blocks (upsampling and attn_block omitted)
        - Reconstructor: linear layer [latent_dim -> behavior_dim]
    """
    def __init__(
        self,
        latent_dim: int,
        behavior_dim: int,
        num_res_blocks: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.behavior_dim = behavior_dim
        self.num_res_blocks = num_res_blocks
        self.dropout = dropout

        # Projector: linear layer [behavior_dim -> latent_dim]
        self.projector = nn.Sequential(
            nn.Linear(behavior_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )

        # Encoder: Resnet Blocks (downsampling and attn_block omitted)
        self.encoder = nn.ModuleList([ResnetBlock1D(latent_dim, latent_dim, dropout=dropout) for _ in range(num_res_blocks)])

        # Decoder: Resnet Blocks (upsampling and attn_block omitted)
        self.decoder = nn.ModuleList([ResnetBlock1D(latent_dim, latent_dim, dropout=dropout) for _ in range(num_res_blocks)])

        # Reconstructor: linear layer [latent_dim -> behavior_dim]
        self.reconstructor = nn.Linear(latent_dim, behavior_dim)

        # get mean and var
        self.fc_mean = nn.Linear(latent_dim, latent_dim)
        self.fc_log_var = nn.Linear(latent_dim, latent_dim)

    def encode(self, x):
        """
        Encode behavior to latent distribution
        """
        x = self.projector(x)   # [B, T, N] -> [B, T, latent_dim]

        x = x.transpose(1, 2)  # [B, T, latent_dim] -> [B, latent_dim, T]
        for block in self.encoder:
            x = block(x)
        x = x.transpose(1, 2)  # [B, latent_dim, T] -> [B, T, latent_dim]

        mean = self.fc_mean(x)
        log_var = self.fc_log_var(x)
        return mean, log_var
    
    def decode(self, z):
        """
        Decode latent to behavior
        """
        z = z.transpose(1, 2)  # [B, T, latent_dim] -> [B, latent_dim, T]
        for block in self.decoder:
            z = block(z)
        z = z.transpose(1, 2)  # [B, latent_dim, T] -> [B, T, latent_dim]

        recon = self.reconstructor(z)
        return recon.transpose(1, 2)  # [B, T, latent_dim] -> [B, N, T]

    def reparameterize(self, mean, log_var):
        """
        Reparameterization trick
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        z = mean + std * eps
        return z

    def forward(self, x):
        """
        Forward pass
        """
        # transpose
        x = x.transpose(1, 2)  # [B, N, T] -> [B, T, N]
        mean, log_var = self.encode(x)  # [B, T, latent_dim]
        z = self.reparameterize(mean, log_var)  # [B, T, latent_dim]
        recon = self.decode(z)  # [B, N, T]
        return recon, mean, log_var, z  # recon is [B, N, T], others are [B, T, latent_dim]



class NeuralVAE(nn.Module):
    """
    Variational Autoencoder for Neural data with einops-optimized operations
    """
    def __init__(
        self,
        proj_config=None,
        encoder_config=None,
        decoder_config=None,
        reconstructor_config=None,
        gru_smooth=False,
        n_layers_gru=1,
        bidirectional=True,
    ):
        super().__init__()
        
        # Default configurations
        if proj_config is None:
            proj_config = {
                'unified_n': 64,
                'base_channel': 128,
                'kernel_size': 3,
                'num_blocks': 2,
                'dropout': 0.1,
                'use_attention': True
            }
        
        if encoder_config is None:
            encoder_config = {
                'ch': 64,
                'ch_mult': (1, 2, 4),
                'num_res_blocks': (2, 2, 2),
                'attn_resolutions': [16],
                'dropout': 0.,
                'resamp_with_conv': True,
                'in_channels': 128,
                'resolution': 1024,
                'z_channels': 8,
                'double_z': False
            }
        
        if decoder_config is None:
            decoder_config = encoder_config.copy() 
            decoder_config['ch'] = decoder_config['ch']*2
        
        if reconstructor_config is None:
            reconstructor_config = {
                'base_channel': 128,
                'out_channels': 1,
                'num_blocks': 2,
                'dropout': 0.,
                'use_attention': False
            }
        
        self.z_channels = encoder_config['z_channels']
        self.double_z = encoder_config.get('double_z', False)
        
        # Build model components
        self.projector = NeuroAdaptiveProjector(**proj_config)
        self.encoder = NeuralEncoder(**encoder_config)
        
        # Calculate projection dimension
        num_downsamples = len(encoder_config['ch_mult']) - 1
        self.encoded_height = proj_config['unified_n'] // (4 ** num_downsamples)
        
        # Total dimension after flattening spatial dimension
        proj_dim = self.encoded_height * self.z_channels
        if self.double_z:
            proj_dim = proj_dim * 2
        
        self.proj_dim = proj_dim

        # Optional temporal GRU smoother (applied between encoder output and posterior heads)
        self.gru_smooth = gru_smooth
        if gru_smooth:
            hidden_size = proj_dim // 2 if bidirectional else proj_dim
            self.temporal_gru = nn.GRU(
                proj_dim, hidden_size,
                num_layers=n_layers_gru,
                batch_first=True,
                bidirectional=bidirectional,
            )

        # Posterior networks
        self.fc_mean = nn.Sequential(
            nn.LayerNorm(self.proj_dim),
            nn.GELU(),
            nn.Linear(self.proj_dim, self.z_channels),
            nn.LayerNorm(self.z_channels),
            nn.GELU(),
            nn.Linear(self.z_channels, self.z_channels)
        )
        
        self.fc_log_var = nn.Sequential(
            nn.LayerNorm(self.proj_dim),
            nn.GELU(),
            nn.Linear(self.proj_dim, self.z_channels),
            nn.LayerNorm(self.z_channels),
            nn.GELU(),
            nn.Linear(self.z_channels, self.z_channels)
        )
        
        # self.post_mlp = nn.Sequential(
        #     nn.LayerNorm(self.z_channels),
        #     nn.GELU(),
        #     nn.Linear(self.z_channels, self.z_channels),
        #     nn.LayerNorm(self.z_channels),
        #     nn.GELU(),
        #     nn.Linear(self.z_channels, self.z_channels)
        # )

        # Prior network (for decoding)
        self.proj_from_z = nn.Sequential(
            nn.Linear(self.z_channels, self.proj_dim),
            nn.GELU(),
        )
        
        self.decoder = NeuralDecoder(**decoder_config)
        self.reconstructor = NeuroReconstructor(**reconstructor_config)
        
        # Store configs
        self.proj_config = proj_config
        self.encoder_config = encoder_config
    
    def encode(self, x):
        """
        Encode neural activity to latent distribution
        
        Args:
            x: [B, N, T] neural activity, N can vary
        
        Returns:
            mean: [B, T, z_channels] posterior mean
            log_var: [B, T, z_channels] posterior log variance
        """
        # Project to standardized space: [B, N, T] -> [B, C, H, T]
        h = self.projector(x) 
        # Encode: [B, C, H, T] -> [B, z_channels, H', T]
        h = self.encoder(h) 
        # Rearrange for posterior network: [B, z_channels, H', T] -> [B, T, (z_channels H')]
        h = rearrange(h, 'b c h t -> b t (c h)')
        # Optional GRU smoothing across time before posterior heads
        if self.gru_smooth:
            self.temporal_gru.flatten_parameters()
            h, _ = self.temporal_gru(h)  # [B, T, proj_dim]
        # Get distribution parameters
        mean = self.fc_mean(h)        # [B, T, z_channels]
        log_var = self.fc_log_var(h)  # [B, T, z_channels]
        return mean, log_var
    
    def reparameterize(self, mean, log_var):
        """
        Reparameterization trick
        
        Args:
            mean: [B, T, z_channels] posterior mean
            log_var: [B, T, z_channels] posterior log variance
        
        Returns:
            z: [B, T, z_channels] sampled latent variable
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        z = mean + std * eps
        return z
    
    def decode(self, z, target_neurons):
        """
        Decode latent variable to neural activity
        
        Args:
            z: [B, T, z_channels] latent variable
            target_neurons: int, number of neurons to reconstruct
        
        Returns:
            recon: [B, N, T] reconstructed neural activity
        """
        # Project from latent to encoder output shape: [B, T, z_channels] -> [B, T, proj_dim]
        # z = self.post_mlp(z)
        z_proj = self.proj_from_z(z)
        
        # Reshape to encoder output format: [B, T, proj_dim] -> [B, z_channels, H', T]
        z_proj = rearrange(
            z_proj, 
            'b t (c h) -> b c h t', 
            c=self.z_channels, 
            h=self.encoded_height
        )
        
        # Decode to projected space: [B, z_channels, H', T] -> [B, C, H, T]
        h = self.decoder(z_proj)
        
        # Reconstruct to original neuron space: [B, C, H, T] -> [B, N, T]
        recon = self.reconstructor(h, target_neurons)
        
        return recon
    
    def forward(self, x):
        """
        Full forward pass
        
        Args:
            x: [B, N, T] neural activity
        
        Returns:
            recon: [B, N, T] reconstructed activity
            mean: [B, T, z_channels] posterior mean
            log_var: [B, T, z_channels] posterior log variance
            z: [B, T, z_channels] sampled latent (for behavior decoding)
        """
        B, N, T = x.shape
        
        # Encode
        mean, log_var = self.encode(x)  # [B, T, z_channels]
        
        # Sample
        z = self.reparameterize(mean, log_var)  # [B, T, z_channels]
        
        # Decode
        recon = self.decode(z, target_neurons=N)  # [B, N, T]
        
        return recon, mean, log_var, z
    
    def reconstruct(self, x, use_mean=False):
        """
        Reconstruct responses (for evaluation)
        
        Args:
            x: [B, N, T] neural activity
            use_mean: if True, use posterior mean instead of sampling
        
        Returns:
            recon: [B, N, T] reconstructed activity
        """
        B, N, T = x.shape
        
        with torch.no_grad():
            mean, log_var = self.encode(x)
            
            if use_mean:
                z = mean
            else:
                z = self.reparameterize(mean, log_var)
            
            recon = self.decode(z, target_neurons=N)
        
        return recon
    
    def get_latent(self, x, use_mean=True):
        """
        Get latent representation
        
        Args:
            x: [B, N, T] neural activity
            use_mean: if True, return mean; else sample
        
        Returns:
            z: [B, T, z_channels] latent representation
        """
        with torch.no_grad():
            mean, log_var = self.encode(x)
            
            if use_mean:
                return mean
            else:
                return self.reparameterize(mean, log_var)
    
    def sample(self, batch_size, num_neurons, num_timepoints, device='cuda', temperature=1.0):
        """
        Generate samples from prior N(0,I)
        
        Args:
            batch_size: number of samples
            num_neurons: number of neurons
            num_timepoints: number of time points
            device: device to use
            temperature: sampling temperature
        
        Returns:
            samples: [batch_size, num_neurons, num_timepoints]
        """
        with torch.no_grad():
            # Sample from standard Gaussian: [B, T, z_channels]
            z = torch.randn(
                batch_size, 
                num_timepoints, 
                self.z_channels,
                device=device
            ) * temperature
            
            # Decode
            samples = self.decode(z, target_neurons=num_neurons)
        
        return samples
 