# This file code from T2M(https://github.com/EricGuo5513/text-to-motion), licensed under the https://github.com/EricGuo5513/text-to-motion/blob/main/LICENSE.
# Copyright (c) 2022 Chuan Guo
from datetime import datetime
import numpy as np
import torch
from utils.metrics import *
from utils.motion_process import *
from collections import OrderedDict


def evaluate_matching_score(eval_wrapper,motion_loaders, file):
    match_score_dict = OrderedDict({})
    R_precision_dict = OrderedDict({})
    activation_dict = OrderedDict({})
    # print(motion_loaders.keys())
    print('========== Evaluating Matching Score ==========')
    for motion_loader_name, motion_loader in motion_loaders.items():
        all_motion_embeddings = []
        score_list = []
        all_size = 0
        matching_score_sum = 0
        top_k_count = 0
        # print(motion_loader_name)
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
                matching_score_sum += dist_mat.trace()
                # import pdb;pdb.set_trace()

                argsmax = np.argsort(dist_mat, axis=1)
                top_k_mat = calculate_top_k(argsmax, top_k=3)
                top_k_count += top_k_mat.sum(axis=0)

                all_size += text_embeddings.shape[0]

                all_motion_embeddings.append(motion_embeddings.cpu().numpy())

            all_motion_embeddings = np.concatenate(all_motion_embeddings, axis=0)
            # import pdb;pdb.set_trace()
            matching_score = matching_score_sum / all_size
            R_precision = top_k_count / all_size
            match_score_dict[motion_loader_name] = matching_score
            R_precision_dict[motion_loader_name] = R_precision
            activation_dict[motion_loader_name] = all_motion_embeddings

        print(f'---> [{motion_loader_name}] Matching Score: {matching_score:.4f}')
        print(f'---> [{motion_loader_name}] Matching Score: {matching_score:.4f}', file=file, flush=True)

        line = f'---> [{motion_loader_name}] R_precision: '
        for i in range(len(R_precision)):
            line += '(top %d): %.4f ' % (i+1, R_precision[i])
        print(line)
        print(line, file=file, flush=True)

    return match_score_dict, R_precision_dict, activation_dict

def evaluate_control(motion_loaders, file):
    l2_dict = OrderedDict({})
    skating_ratio_dict = OrderedDict({})
    trajectory_score_dict = OrderedDict({})

    motion_loader_name = 'text2motion'
    motion_loader = motion_loaders[motion_loader_name]
    print('========== Evaluating Control ==========')
    # all_dist = []
    all_size = 0
    dist_sum = 0
    skate_ratio_sum = 0
    traj_err = []
    traj_err_key = traj_err_key = ["traj_fail_20cm", "traj_fail_50cm", "kps_fail_20cm", "kps_fail_50cm", "kps_mean_err(m)"]
    # print(motion_loader_name)
    with torch.no_grad():
        for idx, batch in enumerate(motion_loader):
            word_embeddings, pos_one_hots, _, sent_lens, motions, m_lens, _, hint = batch
            # process motion
            # sample to motion
            mean_for_eval = motion_loader.dataset.dataloader.dataset.mean_for_eval
            std_for_eval = motion_loader.dataset.dataloader.dataset.std_for_eval
            motions = motions * std_for_eval + mean_for_eval
            motions = motions.float()
            n_joints = 22 if motions.shape[-1] == 263 else 21
            motions = recover_from_ric(motions, n_joints)
            if n_joints == 21:
                # kit
                motions = motions * 0.001
            
            # foot skating error
            if n_joints == 21:
                skate_ratio, skate_vel = calculate_skating_ratio_kit(motions.permute(0, 2, 3, 1))  # [batch_size]
            else:
                skate_ratio, skate_vel = calculate_skating_ratio(motions.permute(0, 2, 3, 1))  # [batch_size]
            skate_ratio_sum += skate_ratio.sum()

            # control l2 error
            # process hint
            mask_hint = hint.view(hint.shape[0], hint.shape[1], n_joints, 3).sum(dim=-1, keepdim=True) != 0
            raw_mean = motion_loader.dataset.dataloader.dataset.t2m_dataset.raw_mean
            raw_std = motion_loader.dataset.dataloader.dataset.t2m_dataset.raw_std
            hint = hint * raw_std + raw_mean
            if n_joints == 21:
                hint = hint * 0.001
            hint = hint.view(hint.shape[0], hint.shape[1], n_joints, 3) * mask_hint
            for motion, h, mask in zip(motions, hint, mask_hint):
                control_error = control_l2(motion.unsqueeze(0).numpy(), h.unsqueeze(0).numpy(), mask.unsqueeze(0).numpy())
                mean_error = control_error.sum() / mask.sum()
                dist_sum += mean_error
                control_error = control_error.reshape(-1)
                mask = mask.reshape(-1)
                err_np = calculate_trajectory_error(control_error, mean_error, mask)
                traj_err.append(err_np)

            all_size += motions.shape[0]

        # l2 dist
        dist_mean = dist_sum / all_size
        l2_dict[motion_loader_name] = dist_mean

        # Skating evaluation
        skating_score = skate_ratio_sum / all_size
        skating_ratio_dict[motion_loader_name] = skating_score

        ### For trajecotry evaluation from GMD ###
        traj_err = np.stack(traj_err).mean(0)
        trajectory_score_dict[motion_loader_name] = traj_err

    print(f'---> [{motion_loader_name}] Control L2 dist: {dist_mean:.4f}')
    print(f'---> [{motion_loader_name}] Control L2 dist: {dist_mean:.4f}', file=file, flush=True)
    print(f'---> [{motion_loader_name}] Skating Ratio: {skating_score:.4f}')
    print(f'---> [{motion_loader_name}] Skating Ratio: {skating_score:.4f}', file=file, flush=True)
    line = f'---> [{motion_loader_name}] Trajectory Error: '
    for (k, v) in zip(traj_err_key, traj_err):
        line += '(%s): %.4f ' % (k, np.mean(v))
    print(line)
    print(line, file=file, flush=True)
    return l2_dict, skating_ratio_dict, trajectory_score_dict

def evaluate_fid(eval_wrapper,groundtruth_loader, activation_dict, file):
    eval_dict = OrderedDict({})
    gt_motion_embeddings = []
    print('========== Evaluating FID ==========')
    with torch.no_grad():
        for idx, batch in enumerate(groundtruth_loader):
            _, _, _, sent_lens, motions, m_lens, _ = batch
            motion_embeddings = eval_wrapper.get_motion_embeddings(
                motions=motions,
                m_lens=m_lens
            )
            gt_motion_embeddings.append(motion_embeddings.cpu().numpy())
    gt_motion_embeddings = np.concatenate(gt_motion_embeddings, axis=0)
    gt_mu, gt_cov = calculate_activation_statistics(gt_motion_embeddings)

    for model_name, motion_embeddings in activation_dict.items():
        mu, cov = calculate_activation_statistics(motion_embeddings)
        # print(mu)
        fid = calculate_frechet_distance(gt_mu, gt_cov, mu, cov)
        print(f'---> [{model_name}] FID: {fid:.4f}')
        print(f'---> [{model_name}] FID: {fid:.4f}', file=file, flush=True)
        eval_dict[model_name] = fid
    return eval_dict

def evaluate_diversity(activation_dict, file, diversity_times):
    eval_dict = OrderedDict({})
    print('========== Evaluating Diversity ==========')
    for model_name, motion_embeddings in activation_dict.items():
        diversity = calculate_diversity(motion_embeddings, diversity_times)
        eval_dict[model_name] = diversity
        print(f'---> [{model_name}] Diversity: {diversity:.4f}')
        print(f'---> [{model_name}] Diversity: {diversity:.4f}', file=file, flush=True)
    return eval_dict

def evaluate_multimodality(eval_wrapper, mm_motion_loaders, file, mm_num_times):
    eval_dict = OrderedDict({})
    print('========== Evaluating MultiModality ==========')
    for model_name, mm_motion_loader in mm_motion_loaders.items():
        mm_motion_embeddings = []
        with torch.no_grad():
            for idx, batch in enumerate(mm_motion_loader):
                # (1, mm_replications, dim_pos)
                motions, m_lens = batch
                motion_embedings = eval_wrapper.get_motion_embeddings(motions[0], m_lens[0])
                mm_motion_embeddings.append(motion_embedings.unsqueeze(0))
        if len(mm_motion_embeddings) == 0:
            multimodality = 0
        else:
            mm_motion_embeddings = torch.cat(mm_motion_embeddings, dim=0).cpu().numpy()
            multimodality = calculate_multimodality(mm_motion_embeddings, mm_num_times)
        print(f'---> [{model_name}] Multimodality: {multimodality:.4f}')
        print(f'---> [{model_name}] Multimodality: {multimodality:.4f}', file=file, flush=True)
        eval_dict[model_name] = multimodality
    return eval_dict

def get_metric_statistics(values, replication_times):
    mean = np.mean(values, axis=0)
    std = np.std(values, axis=0)
    conf_interval = 1.96 * std / np.sqrt(replication_times)
    return mean, conf_interval

def evaluate_motion(eval_wrapper,motion_loaders, file, eval_meta_dir, meta_dir, dataset_name):
    physics_metrics = OrderedDict({
                                    'velocity_noise': OrderedDict({}),
                                    'acceleration_noise': OrderedDict({}),
                                    'skate_ratio': OrderedDict({}),
                                    'force_score': OrderedDict({}),
                                    'speed': OrderedDict({}),
                                    'smoothness': OrderedDict({}),
                                    'floating': OrderedDict({}),
                                    'penetration': OrderedDict({}),
                                    'clipping': OrderedDict({}),
    })

    # change here before every evaluation
    joints_num = 22
    # joints_num = 21

    
    if joints_num == 22:
        mean_for_eval = np.load('./analyse/t2m_mean.npy')
        std_for_eval = np.load('./analyse/t2m_std.npy')
    else:
        mean_for_eval = np.load('./analyse/kit_mean.npy')
        std_for_eval = np.load('./analyse/kit_std.npy')
    print('========== Evaluating Motion ==========')
    for motion_loader_name, motion_loader in motion_loaders.items():

        # if motion_loader_name == 'ground truth':
        # mean_for_eval = np.load(pjoin(eval_meta_dir, f'{dataset_name}_mean.npy'))
        # std_for_eval = np.load(pjoin(eval_meta_dir, f'{dataset_name}_std.npy'))
        """ else:
            mean_for_eval = np.load(pjoin(meta_dir, 'mean.npy'))
            std_for_eval = np.load(pjoin(meta_dir, 'std.npy')) """

        # print(motion_loader_name)
        skate_ratio_sum = 0
        speed_sum = 0
        smooth_sum = 0
        all_size = 0
        score = 0
        a_score = 0
        force_score = 0
        floating_sum = 0
        penetration_sum = 0
        clipping_sum = 0

        # with open("captions.txt", "w", encoding="utf-8") as f:
        with torch.no_grad():
            for idx, batch in enumerate(motion_loader):
                word_embeddings, pos_one_hots, caption, sent_lens, motions, m_lens, _ = batch

                """ # print("caption:", caption)
                for text in caption:
                    f.write(text + "\n") """

                ignore = 0
                for i in range(motions.shape[0]):
                    motion = motions[i].detach().cpu()
                    m_len = m_lens[i]
                    ric_data = motion[:m_len, 4: 4 + (joints_num - 1) * 3]
                    ric_data = ric_data.numpy()
                    velocity = np.diff(ric_data, axis=0)
                    acceleration = np.diff(velocity, axis=0)
                    force_score += np.sum(np.abs(acceleration))
                    
                    fft_values = np.fft.fft(velocity, axis=0)
                    magnitudes = np.abs(fft_values)
                    magnitudes = np.sum(magnitudes, axis=1)
                    magnitudes -= np.min(magnitudes)
                    seq_len = len(magnitudes)
                    cutoff = seq_len // 5
                    noise_freq = np.sum(magnitudes[cutoff:-cutoff])
                    low_freq = np.sum(magnitudes[:cutoff])
                    high_freq = np.sum(magnitudes[-cutoff:])
                    score += noise_freq / (low_freq + high_freq)

                    a_fft_values = np.fft.fft(acceleration, axis=0)
                    a_magnitudes = np.abs(a_fft_values)
                    a_magnitudes = np.sum(a_magnitudes, axis=1)
                    a_magnitudes -= np.min(a_magnitudes)
                    seq_len = len(a_magnitudes)
                    cutoff = seq_len // 5
                    a_noise_freq = np.sum(a_magnitudes[cutoff:-cutoff])
                    a_low_freq = np.sum(a_magnitudes[:cutoff])
                    a_high_freq = np.sum(a_magnitudes[-cutoff:])
                    a_score += a_noise_freq / (a_low_freq + a_high_freq)

                motions = motions * std_for_eval + mean_for_eval
                motions = motions.float()
                n_joints = 22 if motions.shape[-1] == 263 else 21
                motions = recover_from_ric(motions, n_joints) # [batch_size, seq_len, joints_num, 3]
                if n_joints == 21:
                    # kit
                    motions = motions * 0.001
                # foot skating error
                if n_joints == 21:
                    skate_ratio, skate_vel = calculate_skating_ratio_kit(motions.permute(0, 2, 3, 1))  # [batch_size]
                    clipping = calculate_foot_clipping_kit(motions)
                    speed, smooth = calculate_speed_smoothness(motions, "kit")
                else:
                    skate_ratio, skate_vel = calculate_skating_ratio(motions.permute(0, 2, 3, 1))  # [batch_size]
                    clipping = calculate_foot_clipping(motions)
                    speed, smooth = calculate_speed_smoothness(motions, "h3d")
                
                floating, penetration = calculate_floating_and_penetration(motions)
                
                ignore = 0
                for i in range(motions.shape[0]):
                    text = caption[i]
                    if any(kw in text.lower() for kw in ["jump", "stair", "climb", "swim", "crawl", "cartwheel", "sit"]):
                        ignore += 1
                        continue

                    skate_ratio_sum += skate_ratio[i]
                    speed_sum += speed[i]
                    smooth_sum += smooth[i]
                    floating_sum += floating[i]
                    penetration_sum += penetration[i]
                    clipping_sum +=clipping[i]

                """ skate_ratio_sum += skate_ratio.sum()
                speed_sum += speed.sum()
                smooth_sum += smooth.sum()
                floating_sum += floating.sum()
                penetration_sum += penetration.sum()
                clipping_sum += clipping.sum() """
                # print(f"Ignore {ignore} samples")
                all_size += motions.shape[0] - ignore

            physics_metrics['velocity_noise'][motion_loader_name] = score / all_size
            physics_metrics['acceleration_noise'][motion_loader_name] = a_score / all_size
            physics_metrics['skate_ratio'][motion_loader_name] = skate_ratio_sum / all_size
            physics_metrics['force_score'][motion_loader_name] = force_score / all_size
            physics_metrics['speed'][motion_loader_name] = speed_sum / all_size
            physics_metrics['smoothness'][motion_loader_name] = smooth_sum / all_size
            physics_metrics['floating'][motion_loader_name] = floating_sum / all_size
            physics_metrics['penetration'][motion_loader_name] = penetration_sum / all_size
            physics_metrics['clipping'][motion_loader_name] = clipping_sum / all_size

        print(f'---> [{motion_loader_name}] velocity noise: {score / all_size:.4f}')
        print(f'---> [{motion_loader_name}] velocity noise: {score / all_size:.4f}', file=file, flush=True)
        print(f'---> [{motion_loader_name}] acceleration noise: {a_score / all_size:.4f}')
        print(f'---> [{motion_loader_name}] acceleration noise: {a_score / all_size:.4f}', file=file, flush=True)
        print(f'---> [{motion_loader_name}] skate ratio: {skate_ratio_sum / all_size:.4f}')
        print(f'---> [{motion_loader_name}] skate ratio: {skate_ratio_sum / all_size:.4f}', file=file, flush=True)
        print(f'---> [{motion_loader_name}] force score: {force_score / all_size:.4f}')
        print(f'---> [{motion_loader_name}] force score: {force_score / all_size:.4f}', file=file, flush=True)
        print(f'---> [{motion_loader_name}] speed: {speed_sum / all_size:.4f}')
        print(f'---> [{motion_loader_name}] speed: {speed_sum / all_size:.4f}', file=file, flush=True)
        print(f'---> [{motion_loader_name}] smoothness: {smooth_sum / all_size:.4f}')
        print(f'---> [{motion_loader_name}] smoothness: {smooth_sum / all_size:.4f}', file=file, flush=True)
        print(f'---> [{motion_loader_name}] floating: {floating_sum / all_size:.4f}')
        print(f'---> [{motion_loader_name}] floating: {floating_sum / all_size:.4f}', file=file, flush=True)
        print(f'---> [{motion_loader_name}] penetration: {penetration_sum / all_size:.4f}')
        print(f'---> [{motion_loader_name}] penetration: {penetration_sum / all_size:.4f}', file=file, flush=True)
        print(f'---> [{motion_loader_name}] clipping: {clipping_sum / all_size:.4f}')
        print(f'---> [{motion_loader_name}] clipping: {clipping_sum / all_size:.4f}', file=file, flush=True)

    return physics_metrics

def evaluation(eval_wrapper, gt_loader, eval_motion_loaders, log_file, replication_times, diversity_times, mm_num_times, eval_meta_dir, meta_dir, dataset_name, run_mm=False):
    with open(log_file, 'a') as f:
        all_metrics = OrderedDict({
                                    'Matching Score': OrderedDict({}),
                                    'R_precision': OrderedDict({}),
                                    'FID': OrderedDict({}),
                                    'Diversity': OrderedDict({}),
                                    'MultiModality': OrderedDict({}),
                                })
        
        # mkdir for analyse
        """ os.makedirs('./analyse/gt', exist_ok=True)
        os.makedirs('./analyse/vanilla', exist_ok=True)
        os.makedirs('./analyse/acc', exist_ok=True)
        os.makedirs('./analyse/gt_caption', exist_ok=True)
        os.makedirs('./analyse/vanilla_caption', exist_ok=True)
        os.makedirs('./analyse/acc_caption', exist_ok=True) """

        for replication in range(replication_times):
            print(f'Time: {datetime.now()}')
            print(f'Time: {datetime.now()}', file=f, flush=True)
            motion_loaders = {}
            motion_loaders['ground truth'] = gt_loader
            mm_motion_loaders = {}
            # motion_loaders['ground truth'] = gt_loader
            for motion_loader_name, motion_loader_getter in eval_motion_loaders.items():
                motion_loader, mm_motion_loader, eval_generate_time = motion_loader_getter()
                print(f'---> [{motion_loader_name}] batch_generate_time: {eval_generate_time}s', file=f, flush=True)
                motion_loaders[motion_loader_name] = motion_loader
                mm_motion_loaders[motion_loader_name] = mm_motion_loader

            """ for motion_loader_name, motion_loader in motion_loaders.items():
                print(motion_loader_name)
                with torch.no_grad():
                    for idx, batch in enumerate(motion_loader):
                        word_embeddings, pos_one_hots, caption, sent_lens, motions, m_lens, _ = batch
                        if motion_loader_name == 'ground truth':
                            for i in range(motions.shape[0]):
                                np.save(f'./analyse/gt/{idx}_{i}.npy', motions[i].cpu().numpy())
                                np.save(f'./analyse/gt_caption/{idx}_{i}.txt', caption[i])
                        if motion_loader_name == 'text2motion':
                            for i in range(motions.shape[0]):
                                np.save(f'./analyse/vanilla/{idx}_{i}.npy', motions[i].cpu().numpy())
                                np.save(f'./analyse/vanilla_caption/{idx}_{i}.txt', caption[i])
                        if motion_loader_name == 'text2acc':
                            for i in range(motions.shape[0]):
                                np.save(f'./analyse/acc/{idx}_{i}.npy', motions[i].cpu().numpy())
                                np.save(f'./analyse/acc_caption/{idx}_{i}.txt', caption[i]) """

            if replication_times>1:
                print(f'==================== Replication {replication} ====================')
                print(f'==================== Replication {replication} ====================', file=f, flush=True)

            """ with torch.no_grad():
                njoints = 22
                cnt = 0
                motion_loaders['with_gt'] = motion_loaders['text2motion']
                for batch_gt, batch_pred in zip(gt_loader, motion_loaders['with_gt']):
                    _, _, caption_gt, _, motions_gt, _, _ = batch_gt
                    _, _, caption_pred, _, motions_pred, _, _ = batch_pred
                    for i in range(motions_gt.shape[0]):
                        if caption_gt[i] == caption_pred[i]:
                            motions_pred[i, 4+(njoints-1)*3:] = motions_gt[i, 4+(njoints-1)*3:]
                            cnt += 1
                print(f'---> [with_gt] {cnt} captions are matched')

                cnt = 0
                motion_loaders['all_gt'] = motion_loaders['text2motion']
                for batch_gt, batch_pred in zip(gt_loader, motion_loaders['all_gt']):
                    _, _, caption_gt, _, motions_gt, _, _ = batch_gt
                    _, _, caption_pred, _, motions_pred, _, _ = batch_pred
                    for i in range(motions_gt.shape[0]):
                        if caption_gt[i] == caption_pred[i]:
                            motions_pred[i] = motions_gt[i]
                            cnt += 1
                print(f'---> [all_gt] {cnt} captions are matched') """


            mat_score_dict, R_precision_dict, acti_dict = evaluate_matching_score(eval_wrapper, motion_loaders, f)

            physics_dict = evaluate_motion(eval_wrapper, motion_loaders, f, eval_meta_dir, meta_dir, dataset_name)

            fid_score_dict = evaluate_fid(eval_wrapper, gt_loader, acti_dict, f)

            div_score_dict = evaluate_diversity(acti_dict, f, diversity_times)

            if run_mm:
                mm_score_dict = evaluate_multimodality(eval_wrapper, mm_motion_loaders, f, mm_num_times)

            print(f'!!! DONE !!!')
            print(f'!!! DONE !!!', file=f, flush=True)

            for key, item in mat_score_dict.items():
                if key not in all_metrics['Matching Score']:
                    all_metrics['Matching Score'][key] = [item]
                else:
                    all_metrics['Matching Score'][key] += [item]

            for key, item in R_precision_dict.items():
                if key not in all_metrics['R_precision']:
                    all_metrics['R_precision'][key] = [item]
                else:
                    all_metrics['R_precision'][key] += [item]

            for key, item in fid_score_dict.items():
                if key not in all_metrics['FID']:
                    all_metrics['FID'][key] = [item]
                else:
                    all_metrics['FID'][key] += [item]

            for key, item in div_score_dict.items():
                if key not in all_metrics['Diversity']:
                    all_metrics['Diversity'][key] = [item]
                else:
                    all_metrics['Diversity'][key] += [item]

            for key, item in mm_score_dict.items():
                if key not in all_metrics['MultiModality']:
                    all_metrics['MultiModality'][key] = [item]
                else:
                    all_metrics['MultiModality'][key] += [item]

            for key, item in physics_dict.items():
                if key not in all_metrics:
                    all_metrics[key] = OrderedDict({})
                    for k, v in item.items():
                        all_metrics[key][k] = [v]
                else:
                    for k, v in item.items():
                        all_metrics[key][k] += [v]

        mean_dict = {}
        if replication_times>1:
            for metric_name, metric_dict in all_metrics.items():
                print('========== %s Summary ==========' % metric_name)
                print('========== %s Summary ==========' % metric_name, file=f, flush=True)

                for model_name, values in metric_dict.items():
                    # print(metric_name, model_name)
                    mean, conf_interval = get_metric_statistics(np.array(values),replication_times)
                    mean_dict[metric_name + '_' + model_name] = mean
                    # print(mean, mean.dtype)
                    if isinstance(mean, np.float64) or isinstance(mean, np.float32):
                        print(f'---> [{model_name}] Mean: {mean:.4f} CInterval: {conf_interval:.4f}')
                        print(f'---> [{model_name}] Mean: {mean:.4f} CInterval: {conf_interval:.4f}', file=f, flush=True)
                    elif isinstance(mean, np.ndarray):
                        line = f'---> [{model_name}]'
                        for i in range(len(mean)):
                            line += '(top %d) Mean: %.4f CInt: %.4f;' % (i+1, mean[i], conf_interval[i])
                        print(line)
                        print(line, file=f, flush=True)
            return mean_dict
        else:
            return all_metrics
        return None

def evaluation_during_training(eval_wrapper, gt_loader, eval_motion_loaders, log_file):
    with open(log_file, 'a') as f:
        all_metrics = OrderedDict({
                                    'Matching Score': OrderedDict({}),
                                    'R_precision': OrderedDict({}),
                                    'FID': OrderedDict({}),
                                })
        
        print(f'Time: {datetime.now()}')
        print(f'Time: {datetime.now()}', file=f, flush=True)
        motion_loaders = {}
        motion_loaders['ground truth'] = gt_loader
        mm_motion_loaders = {}
        # motion_loaders['ground truth'] = gt_loader
        for motion_loader_name, motion_loader_getter in eval_motion_loaders.items():
            motion_loader, mm_motion_loader, eval_generate_time = motion_loader_getter()
            print(f'---> [{motion_loader_name}] batch_generate_time: {eval_generate_time}s', file=f, flush=True)
            motion_loaders[motion_loader_name] = motion_loader
            mm_motion_loaders[motion_loader_name] = mm_motion_loader

            mat_score_dict, R_precision_dict, acti_dict = evaluate_matching_score(eval_wrapper, motion_loaders, f)
            velocity_dict = evaluate_motion(eval_wrapper, motion_loaders, f)
            fid_score_dict = evaluate_fid(eval_wrapper, gt_loader, acti_dict, f)

            print(f'!!! DONE !!!')
            print(f'!!! DONE !!!', file=f, flush=True)

            for key, item in mat_score_dict.items():
                if key not in all_metrics['Matching Score']:
                    all_metrics['Matching Score'][key] = [item]
                else:
                    all_metrics['Matching Score'][key] += [item]

            for key, item in R_precision_dict.items():
                if key not in all_metrics['R_precision']:
                    all_metrics['R_precision'][key] = [item]
                else:
                    all_metrics['R_precision'][key] += [item]

            for key, item in fid_score_dict.items():
                if key not in all_metrics['FID']:
                    all_metrics['FID'][key] = [item]
                else:
                    all_metrics['FID'][key] += [item]
        return all_metrics
