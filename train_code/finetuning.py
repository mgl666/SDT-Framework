#训练库
from tqdm import tqdm
from torch import nn, optim
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from base_code.MyDataset import MyDataset, Finetuning_Dataset
from base_code.SRResNet import SRResNet
from base_code.utils import loss_visual,AverageMeter
import argparse
import logging
import os
os.chdir('/ndata3/home3/magl/downscaling/train_code/')

def setup_logger(log_file='.log', log_level=logging.INFO):
    logging.basicConfig(
        level=log_level,  # 设置日志级别
        format='%(asctime)s - %(levelname)s - %(message)s',  # 设置输出格式
        handlers=[
            logging.FileHandler(log_file),  # 输出到文件
            logging.StreamHandler()         # 输出到控制台
        ]
    )

def parser():
    parser = argparse.ArgumentParser()
    # model parameters
    parser.add_argument('--BatchSize', type=int, default=16, help='training batch size')
    parser.add_argument('--Epochs', type=int, default=5, help='number of epochs to train for')
    parser.add_argument('--weight_path', type=str, default='../weights/', help='path to weights')
    parser.add_argument('--learning_rate', type=float, default=1e-5, help='learning rate')
    parser.add_argument('--var', type=str, default='msl', help='variables')
    parser.add_argument('--location', type=str, default='East_Asian_Continent', help='location')
    parser.add_argument('--num_workers', type=int, default=8, help='number of workers')
    parser.add_argument('--device', type=str, default='cuda:5', help='device')
    parser.add_argument('--beta', type=float, default=0.5)
    args = parser.parse_args()
    return args

class SpaceLoss(nn.Module):
    def __init__(self):
        super(SpaceLoss, self).__init__()

    def forward(self, inputs):
        a = torch.abs(inputs[:,:,:-1,:] - inputs[:,:,1:,:]).mean()
        b = torch.abs(inputs[:,:,:,:-1] - inputs[:,:,:,1:]).mean()
        return a + b
    

def make_first_downscale(args):
    if not os.path.exists('datasset_temp'):
        os.makedirs('datasset_temp')
    train_data_loader = DataLoader(MyDataset(set='val',var=args.var,location=args.location), batch_size=1, shuffle=False,num_workers=args.num_workers)
    net = SRResNet().to(args.device)
    checkpoint = torch.load(args.weight_path+rf'pretrain_{args.location}_{args.var}.pth')
    net.load_state_dict(checkpoint['net'])
    with torch.no_grad():
        net.eval()
        for i, label in enumerate(tqdm(train_data_loader,position=0,colour='yellow',ncols=85,leave=True)):
            image = label[:,:,::2,::2]
            image = image.to(args.device)
            residual = net(image)
            _ ,_ , h, w = residual.shape
            interpolate = F.interpolate(image, size=(h, w), mode='bicubic')
            first_sr_image = interpolate + residual
            data = (first_sr_image.cpu(), image.cpu())
            torch.save(data, os.path.join('datasset_temp/', f'{i}.pt'))
    return

def train_iter(image, label, net, optimizer, criterion1, criterion2, args):
    net.train()
    # 第二次降尺度，用于训练

    #黑色
    image = image.to(args.device)
    label = label.to(args.device)
    residual  = net(image[:,:,::2,::2])
    _ ,_ , h, w = residual.shape
    interpolate = F.interpolate(image[:,:,::2,::2], size=(h, w), mode='bicubic')
    sr_images_0 = interpolate + residual
    loss0 = criterion1(sr_images_0[:,:,::2,::2], label[:,:,:,:])
    loss_space0 = criterion2(sr_images_0)
    
    #黄色
    residual  = net(image[:,:,::2,1::2])
    _ ,_ , h, w = residual.shape
    interpolate = F.interpolate(image[:,:,::2,1::2], size=(h, w), mode='bicubic')
    sr_images_1 = interpolate + residual
    loss1 = criterion1(sr_images_1[:,:,::2,1:-1:2], label[:,:,:,1:])
    loss_space1 = criterion2(sr_images_1)            
    
    #绿色
    residual  = net(image[:,:,1::2,::2])
    _ ,_ , h, w = residual.shape
    interpolate = F.interpolate(image[:,:,1::2,::2], size=(h, w), mode='bicubic')
    sr_images_2 = interpolate + residual
    loss2 = criterion1(sr_images_2[:,:,1:-1:2,::2], label[:,:,1:,:])
    loss_space2 = criterion2(sr_images_2)            

    #红色
    residual  = net(image[:,:,1::2,1::2])
    _ ,_ , h, w = residual.shape
    interpolate = F.interpolate(image[:,:,1::2,1::2], size=(h, w), mode='bicubic')
    sr_images_3 = interpolate + residual
    loss3 = criterion1(sr_images_3[:,:,1:-1:2,1:-1:2], label[:,:,1:,1:])
    loss_space3 = criterion2(sr_images_3)

    #梯度清零
    optimizer.zero_grad()
    #计算损失
    space=args.beta*(loss_space0+loss_space1+loss_space2+loss_space3)
    loss_all=loss0+loss1+loss2+loss3+space
    #利用loss反向传播计算出本轮的参数梯度
    loss_all.backward()
    #根据梯度更新参数
    optimizer.step()

    return (loss_all, space, loss0, loss1, loss2, loss3), image.size(0)

def first_downscale(net,args):
    with torch.no_grad():
        net.eval()
        #导入数据
        datalist=os.listdir(r'datasset_temp/')

        for file in tqdm(datalist,position=2,colour='blue',ncols=85,leave=False):
            #第一次超分
            _, label = torch.load(os.path.join('datasset_temp/', file))
            label = label.to(args.device)
            residual = net(label)
            _, _, h, w = residual.shape
            interpolate = F.interpolate(label, size=(h, w), mode='bicubic')
            sr_image = interpolate + residual   
            data = (sr_image.cpu(), label.cpu()) 
            torch.save(data, os.path.join('datasset_temp/', file))
    return


def train(args):
    #设置GPU
    device = torch.device(args.device)
    #卷积加速
    torch.backends.cudnn.benchmark = True
    #加载网络
    net = SRResNet().to(device)

    #损失函数
    criterion1 = nn.L1Loss().to(device)
    criterion2 = SpaceLoss().to(device)
    # 初始化优化器
    optimizer = optim.Adam(net.parameters(), lr=args.learning_rate)
    
    #加载权重
    try:
        checkpoint = torch.load(args.weight_path+rf'finetuning_{args.location}_{args.var}.pth')
        epoch_train_loss_all = checkpoint['train_loss_all']
        epoch_train_loss_space = checkpoint['train_loss_space']
        epoch_train_loss_black = checkpoint['train_loss_black']
        epoch_train_loss_yellow = checkpoint['train_loss_yellow']
        epoch_train_loss_red = checkpoint['train_loss_red']
        epoch_train_loss_green = checkpoint['train_loss_green']
        now_epoch = checkpoint['now_epoch']
        net.load_state_dict(checkpoint['net'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.1)
        scheduler.load_state_dict(checkpoint['scheduler'])
        print('load weight successfully')

    except:
        epoch_train_loss_black=AverageMeter()
        epoch_train_loss_yellow=AverageMeter()
        epoch_train_loss_red=AverageMeter()
        epoch_train_loss_green=AverageMeter()
        epoch_train_loss_all=AverageMeter()
        epoch_train_loss_space=AverageMeter()
        checkpoint = torch.load(args.weight_path+rf'pretrain_{args.location}_{args.var}.pth')
        net.load_state_dict(checkpoint['net'])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.1)
        now_epoch = 0
        best = 1000000

    #加载数据
    train_data_loader = DataLoader(Finetuning_Dataset(), batch_size=args.BatchSize, shuffle=True,num_workers=args.num_workers)
    t1=tqdm(range(now_epoch,args.Epochs),unit='epoches',position=0,colour='red',ncols=85)
    for now_epoch in t1:
        #学习率调整
        if now_epoch >= 1:
            scheduler.step() 
        t2=tqdm(train_data_loader, leave=False,position=1,colour='green', total=len(train_data_loader),ncols=85)
        for setp, (image,label) in enumerate(t2):
            loss, n = train_iter(image, label, net, optimizer, criterion1, criterion2, args)
            loss_all, space, loss0, loss1, loss2, loss3 = loss
            epoch_train_loss_all.update(loss_all, n)
            epoch_train_loss_space.update(space, n)
            epoch_train_loss_black.update(loss0, n)
            epoch_train_loss_yellow.update(loss1, n)
            epoch_train_loss_red.update(loss2, n)
            epoch_train_loss_green.update(loss3, n)

        epoch_train_loss_all.eopch_update()
        epoch_train_loss_space.eopch_update()
        epoch_train_loss_black.eopch_update()
        epoch_train_loss_yellow.eopch_update()
        epoch_train_loss_red.eopch_update()
        epoch_train_loss_green.eopch_update()

        #保存模型参数
        checkpoint = {
            'net': net.state_dict(),
            'epoch': args.Epochs,
            'train_loss_all': epoch_train_loss_all,
            'train_loss_space': epoch_train_loss_space,
            'train_loss_black': epoch_train_loss_black,
            'train_loss_yellow': epoch_train_loss_yellow,
            'train_loss_red': epoch_train_loss_red,
            'train_loss_green': epoch_train_loss_green,
            'now_epoch': now_epoch,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict() if scheduler is not None else None
            }
        
        torch.save(checkpoint, args.weight_path+rf'finetuning_{args.location}_{args.var}.pth')
        loss_visual(epoch_train_loss_all.epoch_loss,epoch_train_loss_all.epoch_loss)
        print('\n')

        logging.info('\nepoch: %d, learning_rate: %.8f, \ntrain_loss_all: %.8f, train_loss_space: %.8f, train_loss_black: %.8f, train_loss_yellow: %.8f, train_loss_red: %.8f, train_loss_green: %.8f',++
                now_epoch, optimizer.param_groups[0]['lr'], epoch_train_loss_all.epoch_loss[-1],
                epoch_train_loss_space.epoch_loss[-1], epoch_train_loss_black.epoch_loss[-1],
                epoch_train_loss_yellow.epoch_loss[-1], epoch_train_loss_red.epoch_loss[-1],
                epoch_train_loss_green.epoch_loss[-1])

        first_downscale(net,args)
    return
if __name__ == '__main__':
    args = parser()
    setup_logger(log_file=f'./log/finetuning_{args.location}_{args.var}.log')
    logging.info(args)
    make_first_downscale(args)
    train(args)




