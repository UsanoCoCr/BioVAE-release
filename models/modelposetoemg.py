'''
Neural network architecture description.
'''
import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, dim_model, dropout_p, max_len):
        super().__init__()
        # Modified version from: https://pytorch.org/tutorials/beginner/transformer_tutorial.html
        # max_len determines how far the position can have an effect on a token (window)
        
        # Info
        self.dropout = nn.Dropout(dropout_p)
        
        # Encoding - From formula
        pos_encoding = torch.zeros(max_len, dim_model)
        positions_list = torch.arange(0, max_len, dtype=torch.float).view(-1, 1) # 0, 1, 2, 3, 4, 5
        division_term = torch.exp(torch.arange(0, dim_model, 2).float() * (-math.log(10000.0)) / dim_model) # 1000^(2i/dim_model)
        
        # PE(pos, 2i) = sin(pos/1000^(2i/dim_model))
        pos_encoding[:, 0::2] = torch.sin(positions_list * division_term)
        
        # PE(pos, 2i + 1) = cos(pos/1000^(2i/dim_model))
        pos_encoding[:, 1::2] = torch.cos(positions_list * division_term)
        
        # Saving buffer (same as parameter without gradients needed)
        pos_encoding = pos_encoding.unsqueeze(0)
        self.register_buffer("pos_encoding",pos_encoding)
        
    def forward(self, token_embedding: torch.tensor) -> torch.tensor:
        # Residual connection + pos encoding
        #pdb.set_trace()
        return self.dropout(token_embedding + self.pos_encoding)

class TransformerEnc(nn.Module):
    """
    Model from "A detailed guide to Pytorch's nn.Transformer() module.", by
    Daniel Melchor: https://medium.com/@danielmelchor/a-detailed-guide-to-pytorchs-nn-transformer-module-c80afbc9ffb1
    """
    # Constructor
    def __init__(
        self,
        dim_model,
        num_classes,
        num_heads,
        num_encoder_layers,
        dropout_p,
        dataset,
    ):
        super().__init__()

        # INFO
        self.model_type = "Transformer"
        self.dim_model = dim_model
        self.num_classes = num_classes

        # LAYERS
        self.positional_encoder = PositionalEncoding(dim_model=128, dropout_p=dropout_p, max_len=30)

        if dataset == "Humanml3d":  
            self.conv1 = nn.Conv2d(in_channels=1, out_channels=128, kernel_size=(263,4), stride=(1,1), padding=(0,2))
            # self.conv1 = nn.Conv2d(in_channels=1, out_channels=128, kernel_size=(63*4,4), stride=(1,1), padding=(0,2))
        elif dataset == "KIT":
            self.conv1 = nn.Conv2d(in_channels=1, out_channels=128, kernel_size=(251,4), stride=(1,1), padding=(0,2))
        
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=128, nhead=num_heads)
        self.transformer0 = nn.TransformerEncoder(self.encoder_layer, num_layers=num_encoder_layers)
        self.out = nn.Linear(128, self.num_classes)
        
    def forward(self, src, src_pad_mask=None, tgt_pad_mask=None):
        # Src size must be (bsz, src_len=29, pose_dim=63/60)
        src = src.float()* math.sqrt(self.dim_model) # (bsz, src_len, pose_dim)
        src = torch.unsqueeze(src,dim=1).permute(0,1,3,2) # (bsz, 1, pose_dim, src_len)
        srcorig = self.conv1(src) # (bsz, dim, 1, src_len)
        srcorig = srcorig[:,:,0,:].permute(0,2,1) # (bsz, src_len, dim)
        src = self.positional_encoder(srcorig) # (bsz, src_len, dim)
        transformer_out = self.transformer0(src,src_key_padding_mask=src_pad_mask)
        out0 = self.out(transformer_out)
           
        return out0
      
    def get_tgt_mask(self, size) -> torch.tensor:
        # Generates a squeare matrix where the each row allows one word more to be seen
        mask = torch.tril(torch.ones(size, size) == 1) # Lower triangular matrix
        mask = mask.float()
        mask = mask.masked_fill(mask == 0, float('-inf')) # Convert zeros to -inf
        mask = mask.masked_fill(mask == 1, float(0.0)) # Convert ones to 0
        
        # EX for size=5:
        # [[0., -inf, -inf, -inf, -inf],
        #  [0.,   0., -inf, -inf, -inf],
        #  [0.,   0.,   0., -inf, -inf],
        #  [0.,   0.,   0.,   0., -inf],
        #  [0.,   0.,   0.,   0.,   0.]]
        
        return mask
    
    def create_pad_mask(self, matrix: torch.tensor, pad_token: int) -> torch.tensor:
        # If matrix = [1,2,3,0,0,0] where pad_token=0, the result mask is
        # [False, False, False, True, True, True]
        return (matrix == pad_token)