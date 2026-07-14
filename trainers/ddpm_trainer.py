import torch
import time
import torch.optim as optim
from collections import OrderedDict
from utils.utils import print_current_loss
from os.path import join as pjoin
from models.gaussian_diffusion import DiffusePipeline
from motion_loader import get_dataset_loader, get_motion_loader
from datasets import get_dataset
from eval import EvaluatorModelWrapper
from utils.metrics import *

from diffusers import  DDPMScheduler
from torch.utils.tensorboard import SummaryWriter
import time
import pdb
import sys
import os
from torch.optim.lr_scheduler import ExponentialLR

class DDPMTrainer(object):

    def __init__(self, args, model,accelerator, model_ema=None):
        self.opt = args
        self.accelerator = accelerator
        self.device = self.accelerator.device
        self.model = model
        self.diffusion_steps = args.diffusion_steps
        self.noise_scheduler = DDPMScheduler(num_train_timesteps= self.diffusion_steps,
            beta_schedule=args.beta_schedule,
            variance_type="fixed_small",
            prediction_type= args.prediction_type,
            clip_sample=False)
        self.model_ema = model_ema
        if args.is_train:
            self.mse_criterion = torch.nn.MSELoss(reduction='none')

        accelerator.print('Diffusion_config:\n',self.noise_scheduler.config)

        if self.accelerator.is_main_process:
            starttime = time.strftime("%Y-%m-%d_%H:%M:%S")
            print("Start experiment:", starttime)
            self.writer = SummaryWriter(log_dir=pjoin(args.save_root,'logs_')+starttime[:16],comment=starttime[:16],flush_secs=60)
        self.accelerator.wait_for_everyone()

        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.opt.lr, weight_decay=self.opt.weight_decay)
        self.scheduler = ExponentialLR(self.optimizer, gamma=args.decay_rate) if args.decay_rate>0 else None

    @staticmethod
    def zero_grad(opt_list):
        for opt in opt_list:
            opt.zero_grad()

    def clip_norm(self,network_list):
        for network in network_list:
            self.accelerator.clip_grad_norm_(network.parameters(), self.opt.clip_grad_norm)

    @staticmethod
    def step(opt_list):
        for opt in opt_list:
            opt.step()

    def forward(self, batch_data):
        caption, motions, m_lens = batch_data
        motions = motions.detach().float()

        x_start = motions
        B, T = x_start.shape[:2]
        cur_len = torch.LongTensor([min(T, m_len) for m_len in  m_lens]).to(self.device)
        self.src_mask = self.generate_src_mask(T, cur_len).to(x_start.device)

        # 1. Sample noise that we'll add to the motion
        real_noise = torch.randn_like(x_start)

        # 2. Sample a random timestep for each motion
        t = torch.randint(0, self.diffusion_steps, (B,), device=self.device)
        self.timesteps = t

        # 3. Add noise to the motion according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        x_t = self.noise_scheduler.add_noise(x_start, real_noise, t)

        # 4. network prediction
        self.input = x_t.permute(0, 2, 1)  # (batch_size, dim, motion_length)
        self.prob = torch.rand(1).item()
        self.prediction = self.model(x_t, t, text=caption)
        
        if self.opt.prediction_type =='sample':
            self.target = x_start
        elif self.opt.prediction_type == 'epsilon':
            self.target = real_noise
        elif self.opt.prediction_type == 'v_prediction':
            self.target = self.noise_scheduler.get_velocity(x_start, real_noise, t)

    def masked_l2(self, a, b, mask, weights):
        loss = self.mse_criterion(a, b).mean(dim=-1) # (batch_size, motion_length)
        loss = (loss * mask).sum(-1) / mask.sum(-1) # (batch_size, )
        loss = (loss * weights).mean()
        return loss
    
    def masked_l2_w_acceleration(self, a, b, mask, weights):
        njoints = self.opt.joints_num
        position_a = a[:, :, 4:(4+3*(njoints-1))] # (batch_size, motion_length, 3*(njoints-1))
        position_b = b[:, :, 4:(4+3*(njoints-1))]
        acceleration_a = position_a[:, 2:] - 2 * position_a[:, 1:-1] + position_a[:, :-2] # (batch_size, motion_length-2, 3*(njoints-1))
        acceleration_b = position_b[:, 2:] - 2 * position_b[:, 1:-1] + position_b[:, :-2]
        acceleration_a = torch.cat([torch.zeros_like(position_a[:, :2]), acceleration_a], dim=1) # (batch_size, motion_length, 3*(njoints-1))
        acceleration_b = torch.cat([torch.zeros_like(position_b[:, :2]), acceleration_b], dim=1)
        self.target_acceleration = acceleration_b
        a = torch.cat([a, acceleration_a], dim=-1) # (batch_size, motion_length, dim + 3*(njoints-1))
        b = torch.cat([b, acceleration_b], dim=-1)
        return self.masked_l2(a, b, mask, weights)
    
    def masked_l2_w_physics(self, a, b, mask, weights, acc):
        # acc: (batch_size, motion_length, 3*(njoints-1))
        njoints = self.opt.joints_num
        position_b = b[:, :, 4:(4+3*(njoints-1))] # (batch_size, motion_length, 3*(njoints-1))
        acceleration_b = position_b[:, 2:] - 2 * position_b[:, 1:-1] + position_b[:, :-2] # (batch_size, motion_length-2, 3*(njoints-1))
        acceleration_b = torch.cat([torch.zeros_like(position_b[:, :2]), acceleration_b], dim=1)
        a = torch.cat([2*a, acc], dim=-1) # (batch_size, motion_length, dim + 3*(njoints-1))
        b = torch.cat([2*b, acceleration_b], dim=-1)
        return self.masked_l2(a, b, mask, weights)
        
    def physics_guidance(self):
        Accel_Net = self.model.physics_constraint.physical_model.accel_net
        with torch.no_grad():
            output_accel = Accel_Net(self.input)
            target_accel = self.target_acceleration  # (batch_size, motion_length, 3*(njoints-1))
            weight = torch.ones_like(self.timesteps) # (batch_size, )
            loss = self.masked_l2(output_accel, target_accel, self.src_mask, weight)
        return loss

    def backward_G(self):
        loss_logs = OrderedDict({})
        mse_loss_weights = torch.ones_like(self.timesteps)
        loss_logs['loss_mot_rec']= self.masked_l2_w_acceleration(self.prediction, self.target, self.src_mask, mse_loss_weights)
        self.loss = loss_logs['loss_mot_rec']
        if self.prob > 0.1:
            loss_logs['loss_physics'] = self.physics_guidance()
            self.loss += loss_logs['loss_physics']
        return loss_logs

    def update(self):
        self.zero_grad([self.optimizer])
        loss_logs = self.backward_G()
        self.accelerator.backward(self.loss)
        self.clip_norm([self.model])
        self.step([self.optimizer])

        return loss_logs
    
    def generate_src_mask(self, T, length):
        B = len(length)
        src_mask = torch.ones(B, T)
        for i in range(B):
            for j in range(length[i], T):
                src_mask[i, j] = 0
        return src_mask

    def train_mode(self):
        self.model.train()
        if self.model_ema:
            self.model_ema.train()

    def eval_mode(self):
        self.model.eval()
        if self.model_ema:
            self.model_ema.eval()

    def save(self, file_name,total_it):
        state = {
            'opt_encoder': self.optimizer.state_dict(),
            'total_it': total_it,
            'encoder': self.accelerator.unwrap_model(self.model).state_dict(),
        }
        if self.model_ema:
            state["model_ema"] = self.accelerator.unwrap_model(self.model_ema).module.state_dict()
        torch.save(state, file_name)
        return

    def load(self, model_dir):
        checkpoint = torch.load(model_dir, map_location=self.device)
        self.optimizer.load_state_dict(checkpoint['opt_encoder'])
        if self.model_ema:
            model_ema_dict = checkpoint["model_ema"]
            new_model_ema_dict = {}
            for key, value in model_ema_dict.items():
                new_key = 'module.' + key
                new_model_ema_dict[new_key] = value
            self.model_ema.load_state_dict(new_model_ema_dict, strict=False)
            it = checkpoint.get('total_it', 0)
        self.model.load_state_dict(checkpoint['encoder'], strict=True)
       
        return it

    def train(self, train_loader):
        
        self.best_fid = 100

        self.it = 0
        if self.opt.is_continue:
            model_path = pjoin(self.opt.model_dir, self.opt.continue_ckpt)         
            self.it = self.load(model_path)
            self.accelerator.print(f'continue train from  {self.it} iters in {model_path}')
        start_time = time.time()

        logs = OrderedDict()
        self.dataset = train_loader.dataset
        self.model,self.mse_criterion,self.optimizer,train_loader, self.model_ema = \
        self.accelerator.prepare(self.model,self.mse_criterion,self.optimizer,train_loader,self.model_ema)

        num_epochs = (self.opt.num_train_steps-self.it)//len(train_loader)  + 1 
        self.accelerator.print(f'need to train for {num_epochs} epochs....')
        
        for epoch in range(0, num_epochs):
            self.train_mode()
            for i, batch_data in enumerate(train_loader):
                self.forward(batch_data)
                log_dict = self.update()
                self.it += 1

                if self.model_ema and self.it % self.opt.model_ema_steps == 0:
                    self.accelerator.unwrap_model(self.model_ema).update_parameters(self.model)

                # update logger
                for k, v in log_dict.items():
                    if k not in logs:
                        logs[k] = v
                    else:
                        logs[k] += v
                
                if self.it % self.opt.log_every == 0 :                   
                    mean_loss = OrderedDict({})
                    for tag, value in logs.items():
                        mean_loss[tag] = value / self.opt.log_every
                    logs = OrderedDict()
                    print_current_loss(self.accelerator,start_time, self.it, mean_loss, epoch, inner_iter=i)
                    if self.accelerator.is_main_process:
                        self.writer.add_scalar("loss",mean_loss['loss_mot_rec'],self.it)
                    self.accelerator.wait_for_everyone()

                if self.it >= 50000 and self.it % self.opt.log_every == 0:
                    fid = self.evaluation()
                    print(f'evaluation output FID: {fid}')
                    if fid < self.best_fid:
                        self.best_fid = fid
                        self.save(pjoin(self.opt.model_dir, 'best.tar').format(self.it), self.it)
                        print('save best model')
                
                if self.it % self.opt.save_interval == 0 and self.accelerator.is_main_process:
                    self.save(pjoin(self.opt.model_dir, 'latest.tar').format(self.it), self.it)
                self.accelerator.wait_for_everyone()


                if (self.scheduler is not None) and (self.it % self.opt.update_lr_steps == 0) :
                    self.scheduler.step()

        # Save the last checkpoint if it wasn't already saved.
        if self.it % self.opt.save_interval != 0 and self.accelerator.is_main_process:
            self.save(pjoin(self.opt.model_dir, 'latest.tar'), self.it)

        self.accelerator.wait_for_everyone()
        self.accelerator.print('FINISH')

    def evaluation(self):
        torch.multiprocessing.set_sharing_strategy('file_system')
        self.eval_mode()
        opt = self.opt
        eval_wrapper = EvaluatorModelWrapper(opt)
        eval_batch_size = 32
        gt_loader = get_dataset_loader(opt, eval_batch_size, mode='gt_eval',split='test')
        gen_dataset = get_dataset(opt, mode='eval',split='test')
        pipeline = DiffusePipeline(
            opt = opt,
            model = self.accelerator.unwrap_model(self.model_ema).module,
            diffuser_name = opt.diffuser_name, 
            device=self.device,
            num_inference_steps=opt.num_inference_steps,
            torch_dtype=torch.float32)
        motion_loader_getter = lambda: get_motion_loader(
            opt,
            eval_batch_size,
            pipeline,
            gen_dataset,
            opt.mm_num_samples,
            opt.mm_num_repeats,
        )
        motion_loader, mm_motion_loader, eval_generate_time = motion_loader_getter()
        all_motion_embeddings = []
        top_k_count = 0
        all_size = 0
        with torch.no_grad():
            for idx, batch in enumerate(motion_loader):
                word_embeddings, pos_one_hots, _, sent_lens, motions, m_lens, _ = batch
                text_embeddings, motion_embeddings = eval_wrapper.get_co_embeddings(
                    word_embs=word_embeddings,
                    pos_ohot=pos_one_hots,
                    cap_lens=sent_lens,
                    motions=motions,
                    m_lens=m_lens
                )
                dist_mat = euclidean_distance_matrix(text_embeddings.cpu().numpy(),
                                                     motion_embeddings.cpu().numpy())

                argsmax = np.argsort(dist_mat, axis=1)
                top_k_mat = calculate_top_k(argsmax, top_k=3)
                top_k_count += top_k_mat.sum(axis=0)

                all_size += text_embeddings.shape[0]
                all_motion_embeddings.append(motion_embeddings.cpu().numpy())
            all_motion_embeddings = np.concatenate(all_motion_embeddings, axis=0)
            R_precision = top_k_count / all_size
            for i, r in enumerate(R_precision):
                print(f'R@{i+1}: {r:.4f}')

            gt_motion_embeddings = []
            for idx, batch in enumerate(gt_loader):
                _, _, _, sent_lens, motions, m_lens, _ = batch
                motion_embeddings = eval_wrapper.get_motion_embeddings(
                    motions=motions,
                    m_lens=m_lens
                )
                gt_motion_embeddings.append(motion_embeddings.cpu().numpy())
        gt_motion_embeddings = np.concatenate(gt_motion_embeddings, axis=0)
        gt_mu, gt_cov = calculate_activation_statistics(gt_motion_embeddings)

        mu, cov = calculate_activation_statistics(all_motion_embeddings)
        fid = calculate_frechet_distance(gt_mu, gt_cov, mu, cov)
        print(f'FID: {fid:.4f}')
        self.train_mode()
        return fid
