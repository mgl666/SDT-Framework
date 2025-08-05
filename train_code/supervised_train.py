#训练库
from tqdm import tqdm
from torch import nn, optim
import torch
from torch.utils.data import DataLoader
from base_code.MyDataset import MyDataset
from base_code.SRResNet import SRResNet
from base_code.utils import loss_visual,AverageMeter
import argparse
import logging
import os
os.chdir('/ndata3/home3/magl/downscaling/train_code/')

def setup_logger(log_file='supervised_train.log', log_level=logging.INFO):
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
    parser.add_argument('--batchSize', type=int, default=16, help='training batch size')
    parser.add_argument('--Epochs', type=int, default=20, help='number of epochs to train for')
    parser.add_argument('--weight_path', type=str, default='../weights/', help='path to weights')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--var', type=str, default='msl', help='variables')
    parser.add_argument('--location', type=str, default='Central_North_America', help='location')
    parser.add_argument('--num_workers', type=int, default=8, help='number of workers')
    parser.add_argument('--device', type=str, default='cuda:1', help='device')

    args = parser.parse_args()
    return args

def train_iter(image, label, net, optimizer, criterion, args, device):
    image, label = image.to(device), label.to(device)
    out_image = net(image)
    optimizer.zero_grad()
    train_loss = criterion(out_image, label)
    train_loss.backward()
    optimizer.step()
    return train_loss, image.size(0)

def train(args):
    torch.manual_seed(0)
    #设置GPU
    device = torch.device(args.device)
    #加载网络
    net = SRResNet(activation=None).to(device)

    #损失函数
    criterion = nn.MSELoss().to(device)
    # 初始化优化器
    optimizer = optim.Adam(net.parameters(), lr=args.learning_rate)

    #加载权重
    try:
        checkpoint = torch.load(args.weight_path+rf'supervised_{args.location}_{args.var}.pth')
        epoch_train_loss = checkpoint['train_loss']
        epoch_val_loss = checkpoint['val_loss']
        best = checkpoint['best']
        now_epoch = checkpoint['now_epoch']
        net.load_state_dict(checkpoint['net'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.Epochs, last_epoch=now_epoch)
        scheduler.load_state_dict(checkpoint['scheduler'])
        print('load weight successfully')

    except:
        epoch_train_loss=AverageMeter()
        epoch_val_loss=AverageMeter()
        now_epoch = 0
        best = 1000000
    
    #加载数据
    train_data_loader = DataLoader(MyDataset(set='train',var=args.var,location=args.location), batch_size=args.batchSize, shuffle=True,num_workers=args.num_workers,pin_memory=True)
    val_data_loader = DataLoader(MyDataset(set='val',var=args.var,location=args.location), batch_size=args.batchSize, shuffle=False,num_workers=args.num_workers,pin_memory=True)

    all_iterations = len(train_data_loader)

    #卷积加速
    torch.backends.cudnn.benchmark = True


    t1=tqdm(range(now_epoch,args.Epochs+1),unit='epoches',position=0,colour='red',ncols=85)


    for now_epoch in t1:
        net.train()
        #学习率调整
        if now_epoch == 0:
            warmup = True
            scheduler = None
        else:
            warmup = False
            if now_epoch == 1:
                for p in optimizer.param_groups:
                    p['lr'] = args.learning_rate
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.Epochs)
            elif now_epoch > 1:
                scheduler.step()

        t2=tqdm(train_data_loader, leave=False,position=1,colour='green', total=len(train_data_loader),ncols=85)

        
        for step, label in enumerate(t2):
            image = label[:,:,::2,::2]
            if warmup:
                for p in optimizer.param_groups:
                    p['lr'] = args.learning_rate * (step + 1) / all_iterations
            loss, n = train_iter(image, label, net, optimizer, criterion, args, device)
            epoch_train_loss.update(loss, n)
        epoch_train_loss.eopch_update()

        with torch.no_grad():
            net.eval()
            t3=tqdm(val_data_loader, leave=False,position=2,colour='yellow', total=len(val_data_loader),ncols=85)
            for i, label in enumerate(t3):
                image = label[:,:,::2,::2]
                image, label = image.to(device), label.to(device)
                out_image = net(image)
                test_loss = criterion(out_image, label)
                epoch_val_loss.update(test_loss, image.size(0))
            epoch_val_loss.eopch_update()
        #保存模型参数

        if epoch_val_loss.epoch_loss[-1] < best:
            best = epoch_val_loss.epoch_loss[-1]
        checkpoint = {
            'net': net.state_dict(),
            'epoch': args.Epochs,
            'train_loss': epoch_train_loss,
            'val_loss': epoch_val_loss,
            'best': best,
            'now_epoch': now_epoch,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict() if scheduler is not None else None
            }
        torch.save(checkpoint, args.weight_path+rf'supervised_{args.location}_{args.var}.pth')
        loss_visual(epoch_train_loss.epoch_loss,epoch_val_loss.epoch_loss)
        print('\n')

        logging.info('\nepoch: %d, learning_rate: %.6f, \ntrain_loss: %.8f, val_loss: %.8f, best: %.8f',
             now_epoch, optimizer.param_groups[0]['lr'], epoch_train_loss.epoch_loss[-1],
             epoch_val_loss.epoch_loss[-1], best)

if __name__ == '__main__':
    args = parser()
    setup_logger(log_file=f'./log/supervised_{args.location}_{args.var}.log')
    logging.info(args)
    train(args)
    
   