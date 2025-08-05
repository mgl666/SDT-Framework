import numpy as np
import os
os.chdir('/ndata3/home3/magl/downscaling/figure/fig5.score_code')
from tqdm import tqdm
import numpy as np
import os
from base_code.utils import rmse,mae,psnr
from base_code.utils import AverageMeter
import argparse
from base_code.MyDataset import MyDataset
from base_code.SRResNet import SRResNet
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch
import matplotlib.pyplot as plt
import numpy as np
import pickle

def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--var', type=str, default='msl', help='variables')
    parser.add_argument('--weight_path', type=str, default='../../weights/', help='path to weights')
    parser.add_argument('--location', type=str, default='Central_North_America', help='location')
    parser.add_argument('--device', type=str, default='cuda:6', help='device')
    args = parser.parse_args()
    return args

def score(args):
    var = args.var
    
    if var == 't2m':
        mean = 278.785
        std = 21.3201
        max_var = 320
    elif var == 'u10':
        mean = -0.141862
        std = 5.61045
        max_var = 20
    elif var == 'v10':
        mean = 0.225758
        std = 4.79822
        max_var = 20
    elif var == 'msl':
        mean = 100981
        std = 1336.21
        max_var = 150000

    data = MyDataset(set='test',var=args.var,location=args.location)
    test_data_loader = DataLoader(data, batch_size=1, shuffle=False)
    #监督学习
    supervised_model = SRResNet(activation=None).to(args.device)
    supervised_checkpoint = torch.load(args.weight_path+rf'supervised_{args.location}_{args.var}.pth',map_location=args.device)
    supervised_model.load_state_dict(supervised_checkpoint['net'])
    supervised_model.eval()
    #预训练
    pretrain_model = SRResNet().to(args.device)
    pretrain_model_checkpoint = torch.load(args.weight_path+rf'pretrain_{args.location}_{args.var}.pth',map_location=args.device)
    pretrain_model.load_state_dict(pretrain_model_checkpoint['net'])
    pretrain_model.eval()
    #微调
    finetuning_model = SRResNet().to(args.device)
    finetuning_model_checkpoint = torch.load(args.weight_path+rf'finetuning_{args.location}_{args.var}.pth',map_location=args.device)
    finetuning_model.load_state_dict(finetuning_model_checkpoint['net'])
    finetuning_model.eval()

    
    mae_meter = []
    rmse_meter = []
    psnr_meter = []
    for _ in range(4):
        mae_meter.append(AverageMeter())
        rmse_meter.append(AverageMeter())
        psnr_meter.append(AverageMeter())


    for i, label in enumerate(tqdm(test_data_loader)):
        label = label.to(args.device)
        image = label[:,:,::2,::2]
        _, _, h, w = label.shape
        # 插值
        interpolate = F.interpolate(image, size=(h, w), mode='bicubic')
        with torch.no_grad():
            # 监督学习
            supervised = supervised_model(image)
            # 预训练
            pretrain = pretrain_model(image)+interpolate
            # 微调
            finetuning = finetuning_model(image)+interpolate



        table = [interpolate.cpu().numpy(),pretrain.cpu().numpy(),finetuning.cpu().numpy(),supervised.cpu().numpy()]
        table = np.array(table)*std+mean
        label = label.cpu().numpy()*std+mean
        for k in range(len(table)):
            mae_meter[k].update(mae(label, table[k]))
            rmse_meter[k].update(rmse(label, table[k]))
            psnr_meter[k].update(psnr(label, table[k],max_var=max_var))
    return mae_meter,rmse_meter,psnr_meter


if __name__ == '__main__':
    args = parser()
    # 传入参数
    var_table = ['t2m','msl','u10','v10']
    # score_dict = dict()

    # for var in var_table:
    #     args.var = var
    #     score_dict[f'{var}_mae_meter'],score_dict[f'{var}_rmse_meter'],score_dict[f'{var}_psnr_meter'] = score(args)
    #     print(f'{var}')
    #     print('MAE:', score_dict[f'{var}_mae_meter'][0].avg, score_dict[f'{var}_mae_meter'][1].avg, score_dict[f'{var}_mae_meter'][2].avg, score_dict[f'{var}_mae_meter'][3].avg)
    #     print('RMSE:', score_dict[f'{var}_rmse_meter'][0].avg, score_dict[f'{var}_rmse_meter'][1].avg, score_dict[f'{var}_rmse_meter'][2].avg, score_dict[f'{var}_rmse_meter'][3].avg)
    #     print('PSNR:', score_dict[f'{var}_psnr_meter'][0].avg, score_dict[f'{var}_psnr_meter'][1].avg, score_dict[f'{var}_psnr_meter'][2].avg, score_dict[f'{var}_psnr_meter'][3].avg)
        


    # # 保存字典到文件
    # with open(f'score_{args.location}.pkl', 'wb') as f:
    #     pickle.dump(score_dict, f)
    with open(f'score_{args.location}.pkl', 'rb') as f:
        score_dict = pickle.load(f)


#%%
    # 创建子图
    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(15, 10), dpi=400)
    # 定义指标标签
    labels = ['MAE', 'RMSE', 'PSNR']
    # 创建一个索引数组，用于定位每组数据的条形图
    x = np.arange(len(labels))  # [0, 1, 2, 3]

    # 设置条形图宽度
    width = 0.2

    for num, var in enumerate(var_table):
        # 创建子图
        ax1 = ax[num//2, num%2]
    # 假设这些是从 mae_meter, rmse_meter, psnr_meter 中获取的四个指标的值
        bicubic = [score_dict[f'{var}_mae_meter'][0].avg, score_dict[f'{var}_rmse_meter'][0].avg, score_dict[f'{var}_psnr_meter'][0].avg]
        pretrain = [score_dict[f'{var}_mae_meter'][1].avg, score_dict[f'{var}_rmse_meter'][1].avg, score_dict[f'{var}_psnr_meter'][1].avg]
        finetuning = [score_dict[f'{var}_mae_meter'][2].avg, score_dict[f'{var}_rmse_meter'][2].avg, score_dict[f'{var}_psnr_meter'][2].avg]
        supervised = [score_dict[f'{var}_mae_meter'][3].avg, score_dict[f'{var}_rmse_meter'][3].avg, score_dict[f'{var}_psnr_meter'][3].avg]


        # 绘制 MAE, RMSE, y 轴）
        rects1 = ax1.bar(x - 1.5 * width, bicubic[:-1]+[0], width, label='Bicubic')  # 只绘制前三个指标
        rects2 = ax1.bar(x - 0.5 * width, pretrain[:-1]+[0], width, label='Pretrain')
        rects3 = ax1.bar(x + 0.5 * width, finetuning[:-1]+[0], width, label='SDT-Framework')
        rects4 = ax1.bar(x + 1.5 * width, supervised[:-1]+[0], width, label='Supervised')

        # 设置第一个 y 轴
        if var == 't2m':
            ax1.set_ylim(0, 0.9)
        elif var == 'u10' or var == 'v10':
            ax1.set_ylim(0, 0.5)
        elif var == 'msl':
            ax1.set_ylim(0, 30)
        if num%2 == 0:
            ax1.set_ylabel('MAE, RMSE', color='tab:blue', fontsize=20)
        ax1.tick_params(axis='y', labelcolor='tab:blue', labelsize=15)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=18)  # 只显示 MAE, RMSE,
        ax1.set_title(f'{var}',fontsize=25,loc='left')

        


        # 标注数字
        for i, rect in enumerate(rects1):
            if i == 2:
                break
            ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),  # 在条形上方显示数字
                    f'{bicubic[i]:.2f}', ha='center', va='bottom', fontsize=12)  # 自定义显示格式
        for i, rect in enumerate(rects2):
            if i == 2:
                break
            ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                    f'{pretrain[i]:.2f}', ha='center', va='bottom', fontsize=12)
        for i, rect in enumerate(rects3):
            if i == 2:
                break
            ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                    f'{finetuning[i]:.2f}', ha='center', va='bottom', fontsize=12)
        for i, rect in enumerate(rects4):
            if i == 2:
                break
            ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                    f'{supervised[i]:.2f}', ha='center', va='bottom', fontsize=12)

        # 创建第二个 y 轴（用于 PSNR）
        ax2 = ax1.twinx()  # 创建一个共享 x 轴的第二个 y 轴
        rects_psnr1 = ax2.bar(x - 1.5 * width, [0, 0, bicubic[-1]], width, label='Bicubic')  # 仅绘制 PSNR
        rects_psnr2 = ax2.bar(x - 0.5 * width, [0, 0, pretrain[-1]], width, label='Pretrain')
        rects_psnr3 = ax2.bar(x + 0.5 * width, [0, 0, finetuning[-1]], width, label='SDT-Framework')
        rects_psnr4 = ax2.bar(x + 1.5 * width, [0, 0, supervised[-1]], width, label='Supervised')

        # 设置第二个 y 轴
        if var == 't2m':
            ax2.set_ylim(45, 65)
        elif var == 'u10' or var == 'v10':
            ax2.set_ylim(30, 45)
        elif var == 'msl':
            ax2.set_ylim(60, 90)
        if num%2 == 1:
            ax2.set_ylabel('PSNR', color='tab:red', fontsize=20)
        ax2.tick_params(axis='y', labelcolor='tab:red', labelsize=15)

        # 标注数字
        for i, rect in enumerate(rects_psnr1):
            if i == 2:
                ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                        f'{bicubic[-1]:.2f}', ha='center', va='bottom', fontsize=12)
        for i, rect in enumerate(rects_psnr2):
            if i == 2:
                ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                        f'{pretrain[-1]:.2f}', ha='center', va='bottom', fontsize=12)
        for i, rect in enumerate(rects_psnr3):
            if i == 2:
                ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                        f'{finetuning[-1]:.2f}', ha='center', va='bottom', fontsize=12)
        for i, rect in enumerate(rects_psnr4):
            if i == 2:
                ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                        f'{supervised[-1]:.2f}', ha='center', va='bottom', fontsize=12)


    # 添加图例
    ax[0,0].legend(loc='upper left',fontsize=13)

    # 标题
    fig.suptitle(f'(b){args.location}',fontsize=35, x=0, ha='left')

    # 展示图形
    plt.tight_layout()
    plt.show()  
    fig.savefig(f'score_{args.location}.png')
