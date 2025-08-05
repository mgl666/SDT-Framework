import matplotlib.pyplot as plt
import matplotlib
matplotlib.set_loglevel('warning')
#%%loss可视化
def loss_visual(loss1,loss2):
    epoch=list(range(1,len(loss1)+1))
    # 设置画布，创建一个包含2行1列的子图布局
    fig = plt.figure(figsize=(12, 8), dpi=300)
    ax = fig.add_subplot()
    # 在第一个子图上画损失曲线
    ax.plot(epoch, loss1, marker='o', color='b', label='TrainLoss')
    ax.plot(epoch, loss2, marker='o', color='r', label='ValLoss')
    ax.set_title('Training Loss 1 over Epochs')
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True)
    plt.savefig('loss.png')
    plt.close(fig)

    
class AverageMeter(object):

    def __init__(self):
        self.reset()
        self.epoch_loss = []

    def reset(self):
        self.avg = 0
        self.sum = 0
        self.cnt = 0

    def update(self, val, n=1):
        self.sum += val * n
        self.cnt += n
        self.avg = self.sum / self.cnt
    def eopch_update(self):
        self.epoch_loss.append(self.avg.item())
        self.reset()
