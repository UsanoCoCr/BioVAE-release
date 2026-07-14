import torch
import torch.nn as nn

from .modelposetoemg import TransformerEnc as PoseToEmg

def smooth_acceleration(pred_q_ddot, B, T, dim, window_size=5):
    # pred_q_ddot: [B*T, dim]
    pred_q_ddot = pred_q_ddot.view(B, T, dim)

    padding = window_size // 2
    pred_q_ddot_padded = torch.nn.functional.pad(pred_q_ddot, (0, 0, padding, padding), mode='reflect')
    kernel = torch.ones(dim, 1, window_size).to(pred_q_ddot.device) / window_size
    pred_q_ddot_smooth = torch.nn.functional.conv1d(pred_q_ddot_padded.transpose(1, 2), kernel, groups=dim)
    pred_q_ddot_smooth = pred_q_ddot_smooth.transpose(1, 2)

    return pred_q_ddot_smooth.reshape(B*T, dim)

class physic_v15(nn.Module):
    def __init__(self, dataset):
        super(physic_v15, self).__init__()
        self.acceleration_weight = 1.0
        # self.acceleration_joint = ["left_knee", "left_ankle", "left_foot"]

        if dataset == "KIT":
            self.input_length = 251
            self.dt = 1.0 / 12.5
            self.njoints = 21

        elif dataset == "Humanml3d":
            self.input_length = 263
            self.dt = 1.0 / 20.0
            self.njoints = 22

        self.dim = (self.njoints - 1) * 3
        self.hidden_dim = 512
        self.max_frames = 196

        self.lstm_layers = 2
        # self.lstm = nn.LSTM(self.input_length + self.dim, self.hidden_dim, batch_first=True, num_layers=self.lstm_layers)
        self.lstm = nn.GRU(self.input_length + self.dim, self.hidden_dim, batch_first=True, num_layers=self.lstm_layers)
        self.lstm_fc = nn.Linear(self.hidden_dim, self.input_length)
        # if bidirectional
        # self.lstm = nn.GRU(self.input_length + self.dim, self.hidden_dim, batch_first=True, num_layers=self.lstm_layers, bidirectional=True, dropout=0.1)
        # self.lstm_fc = nn.Linear(self.hidden_dim * 2, self.input_length)
        self.accel_net = accel_net(dataset)

    def forward(self, x):
        x = x.squeeze(2) # [bsz, njoints, max_frames]
        B, D, T = x.shape
        output = x.clone()

        # calculate acceleration
        pred_q_ddot = self.accel_net(x) # [bsz, max_frames, D]

        # customize acceleration
        # pred_q_ddot = self.customize_acceleration(pred_q_ddot)
        
        # use q_ddot to predict q
        q = x.permute(0, 2, 1) # [bsz, max_frames, D]
        pred_q = self.inverse_kinemetics(pred_q_ddot, q, B, T)
        output = 0.5 * (pred_q + q)
        output = output.permute(0, 2, 1).unsqueeze(2) # [bsz, njoints, 1, max_frames]
        return output

    def inverse_kinemetics(self, pred_q_ddot, q, B, T):
        """
        pred_q_ddot: [B, T, dim], the output of physics model 
        q: [B, T, D], raw input
        """
        pred_q = torch.zeros_like(q)

        h0 = torch.zeros(self.lstm_layers, B, self.hidden_dim).to(q.device)
        # c0 = torch.zeros(self.lstm_layers, B, self.hidden_dim).to(q.device)
        # if bidirectional
        # h0 = torch.zeros(self.lstm_layers * 2, B, self.hidden_dim).to(q.device)

        for t in range(T):
            weight_q = q[:, t, :] * self.acceleration_weight
            x_t = torch.cat([weight_q, pred_q_ddot[:, t, :]], dim=-1)  # [B, D+dim]
            # x_t = torch.cat([q[:, t, :], pred_q_ddot[:, t, :]], dim=-1)  # [B, D+dim]
            # x_t *= self.acceleration_weight
            lstm_out, h0 = self.lstm(x_t.unsqueeze(1), h0)  # [B, 1, hidden_dim]
            # lstm_out, (h0, c0) = self.lstm(x_t.unsqueeze(1), (h0, c0))  # [B, 1, hidden_dim]
            pred_q[:, t, :] = self.lstm_fc(lstm_out.squeeze(1))  # [B, D]

        return pred_q

class accel_net(nn.Module):
    def __init__(self, dataset):
        super(accel_net, self).__init__()

        if dataset == "KIT":
            self.input_length = 251
            self.dt = 1.0 / 12.5
            self.njoints = 21

        elif dataset == "Humanml3d":
            self.input_length = 263
            self.dt = 1.0 / 20.0
            self.njoints = 22

        self.dim = (self.njoints - 1) * 3
        self.hidden_dim = 512
        self.max_frames = 196

        self.motion_mlp = nn.Linear(self.dim, self.hidden_dim)
        self.motion_mlp_out = nn.Linear(self.hidden_dim, self.hidden_dim // 2)
        self.muscle_mlp = nn.Linear(8, self.hidden_dim // 2)
        self.muscle_mlp_out = nn.Linear(self.hidden_dim // 2, self.dim)
        self.physics_decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.hidden_dim,
            nhead=8,
            batch_first=True
        )
        self.physics_decoder = nn.TransformerDecoder(
            self.physics_decoder_layer,
            num_layers=2
        )

        self.muscle_decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.hidden_dim // 2, # 256
            nhead=8,
            batch_first=True
        )
        self.muscle_decoder = nn.TransformerDecoder(
            self.muscle_decoder_layer,
            num_layers=2
        )

        self.physical_positional_encoding = nn.Parameter(torch.randn(1, 1, self.hidden_dim))
        self.muscle_positional_encoding = nn.Parameter(torch.randn(1, 1, self.hidden_dim // 2))

        self.M_layer = [self.hidden_dim, 1024, 1024, (1+self.dim)*self.dim//2]
        self.F_layer = [self.hidden_dim, 1024, 256, self.dim]
        self.C_layer = [self.hidden_dim, 1024, 256, self.dim]

        self.M_net = nn.Sequential(
            nn.Linear(self.M_layer[0], self.M_layer[1]),
            nn.ReLU(),
            nn.Linear(self.M_layer[1], self.M_layer[2]),
            nn.ReLU(),
            nn.Linear(self.M_layer[2], self.M_layer[3]),
        )
        self.F_net = nn.Sequential(
            nn.Linear(self.F_layer[0], self.F_layer[1]),
            nn.ReLU(),
            nn.Linear(self.F_layer[1], self.F_layer[2]),
            nn.ReLU(),
            nn.Linear(self.F_layer[2], self.F_layer[3]),
        )
        self.C_net = nn.Sequential(
            nn.Linear(self.C_layer[0], self.C_layer[1]),
            nn.ReLU(),
            nn.Linear(self.C_layer[1], self.C_layer[2]),
            nn.ReLU(),
            nn.Linear(self.C_layer[2], self.C_layer[3]),
        )

        if dataset == "Humanml3d":
            self.pose2emg = PoseToEmg(dim_model=256, num_classes=8, num_heads=8, num_encoder_layers=6, dropout_p=0.1, dataset="Humanml3d")
            self.segment_length = 29
            # self.reset_parameters()

        if dataset == "KIT":
            self.pose2emg = PoseToEmg(dim_model=256, num_classes=8, num_heads=8, num_encoder_layers=6, dropout_p=0.1, dataset="KIT")
            self.segment_length = 29

    def reset_parameters(self):
        # load pose2emg model
        # checkpoint = torch.load('./checkpoints/muscle/pose2emgmodel.pth')
        checkpoint = torch.load('./checkpoints/muscle/fullpose2emgmodel.pth')
        self.pose2emg.load_state_dict(checkpoint)
        print("Load pretrained 6 layer muscle models successfully!")

    def physics_forward(self, motion, muscle, B, T, D):
        # motion: [bsz, max_frame, hidden_dim]
        # muscle: [bsz, max_frame, hidden_dim]
        # decoder with causal attention
        position = torch.arange(motion.shape[1], device=motion.device).unsqueeze(0).unsqueeze(-1)
        motion += self.physical_positional_encoding[:, :T, :] * position
        attn_mask = torch.triu(torch.ones(T, T, device=motion.device), diagonal=1).bool()
        feature_p = self.physics_decoder(motion, motion, tgt_mask=attn_mask) # [B, max_frame, hidden_dim]
        feature_p = feature_p.reshape(B*T, -1) # [B*T, hidden_dim]

        muscle += self.muscle_positional_encoding[:, :T, :] * position
        motion = self.motion_mlp_out(motion) # [B, max_frame, hidden_dim/2]
        feature_m = self.muscle_decoder(motion, muscle) # [B, max_frame, hidden_dim/2]
        pred_muscle = self.muscle_mlp_out(feature_m) # [B, max_frame, dim]
        pred_muscle = pred_muscle.reshape(B*T, -1) # [B*T, dim]

        pred_M = self.M_net(feature_p.clone())
        pred_C = self.C_net(feature_p.clone())
        pred_F = self.F_net(feature_p.clone())

        parallel_B = B*T

        pred_M_inv = torch.zeros((parallel_B, self.dim, self.dim)).to(feature_p.device)
        tril_indices = torch.tril_indices(row=self.dim, col=self.dim, offset=0)
        pred_M_inv[:,tril_indices[0], tril_indices[1]] = pred_M
        pred_M_inv[:,tril_indices[1], tril_indices[0]] = pred_M
        pred_q_ddot = (pred_M_inv @ (pred_F - pred_C + pred_muscle).unsqueeze(2)).squeeze(2) # [B*T, dim]
        return smooth_acceleration(pred_q_ddot, B, T, self.dim) # [B*T, dim]

    def forward(self, x):
        # x: [bsz, njoints, max_frames]
        joint_position = x[:, 4:(4+3*(self.njoints-1)), :]
        # rot_position = x[:, 4+(self.njoints-1)*3:4+(self.njoints-1)*9, :]
        # local_velocity = x[:, 4+(self.njoints-1)*9:4+(self.njoints-1)*9+self.njoints*3, :]
        # muscle_q = torch.cat([joint_position, rot_position, local_velocity], dim=1).permute(0, 2, 1)

        # use q to predict muscle
        # muscle = self.muscle_prediction(muscle_q) # [bsz, max_frames, D]
        muscle = self.muscle_prediction(x.permute(0, 2, 1)) # [bsz, max_frames, D]

        # use physics to predict q_ddot
        q = joint_position.permute(0, 2, 1) # [bsz, max_frames, D]
        motion = self.motion_mlp(q) # [bsz, max_frames, hidden_dim]
        B, T, D = motion.shape
        pred_q_ddot = self.physics_forward(motion, muscle, B, T, D).view(B, T, self.dim) # [B, T, dim]

        return pred_q_ddot # [B, T, dim]

    def muscle_prediction(self, muscle_q):
        # muscle_q: [bsz, max_frames, D]

        original_length = muscle_q.shape[1]
        total_length = muscle_q.shape[1]
        if total_length % self.segment_length != 0:
            padding_size = self.segment_length - (total_length % self.segment_length)
            padding = torch.zeros((muscle_q.shape[0], padding_size, muscle_q.shape[2]), device=muscle_q.device)
            muscle_q = torch.cat([muscle_q, padding], dim=1)

        segments = muscle_q.split(self.segment_length, dim=1)

        emg_outputs = []
        for segment in segments:
            emg_output = self.pose2emg(segment)
            emg_outputs.append(emg_output[:, :-1])

        emg_prediction = torch.cat(emg_outputs, dim=1)
        emg_prediction = emg_prediction[:, :original_length, :]

        emg_prediction = self.muscle_mlp(emg_prediction) # [bsz, max_frames, hidden_dim]
        return emg_prediction # [bsz, max_frames, hidden_dim]