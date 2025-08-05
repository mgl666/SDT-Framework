import torch
from torch import nn
import math

class ConvolutionalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, batch_norm=False, activation=None):
        super(ConvolutionalBlock, self).__init__()
        # A container that will hold the layers in this convolutional block
        layers = list()
        # A convolutional layer
        layers.append(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                      padding=kernel_size // 2))

        # A batch normalization (BN) layer, if wanted
        if batch_norm is True:
            layers.append(nn.BatchNorm2d(num_features=out_channels))

        # An activation layer, if wanted
        if activation == 'prelu':
            layers.append(nn.PReLU())
        elif activation == 'leakyrelu':
            layers.append(nn.LeakyReLU(0.2))
        elif activation == 'tanh':
            layers.append(nn.Tanh())
            
        # Put together the convolutional block as a sequence of the layers in this container
        self.conv_block = nn.Sequential(*layers)

    def forward(self, input):
        output = self.conv_block(input)  # (N, out_channels, w, h)
        return output

class ResidualBlock(nn.Module):
    def __init__(self, kernel_size=3, n_channels=64):
        super(ResidualBlock, self).__init__()
        # The first convolutional block
        self.conv_block1 = ConvolutionalBlock(in_channels=n_channels, out_channels=n_channels, kernel_size=kernel_size,
                                              batch_norm=True, activation='PReLu')
        # The second convolutional block
        self.conv_block2 = ConvolutionalBlock(in_channels=n_channels, out_channels=n_channels, kernel_size=kernel_size,
                                              batch_norm=True, activation=None)
    def forward(self, input):
        residual = input  # (N, n_channels, w, h)
        output = self.conv_block1(input)  # (N, n_channels, w, h)
        output = self.conv_block2(output)  # (N, n_channels, w, h)
        output = output + residual  # (N, n_channels, w, h)
        return output

class SubPixelConvolutionalBlock(nn.Module):
    def __init__(self, kernel_size=3, n_channels=64, scaling_factor=2):
        super(SubPixelConvolutionalBlock, self).__init__()
        # A convolutional layer that increases the number of channels by scaling factor^2, followed by pixel shuffle and PReLU
        self.conv = nn.Conv2d(in_channels=n_channels, out_channels=n_channels * (scaling_factor ** 2),
                              kernel_size=kernel_size, padding=kernel_size // 2)
        # These additional channels are shuffled to form additional pixels, upscaling each dimension by the scaling factor
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor=scaling_factor)
        self.prelu = nn.PReLU()

    def forward(self, input):
        output = self.conv(input)  # (N, n_channels * scaling factor^2, w, h)
        output = self.pixel_shuffle(output)  # (N, n_channels, w * scaling factor, h * scaling factor)
        output = self.prelu(output)  # (N, n_channels, w * scaling factor, h * scaling factor)
        return output
    
class Constants_Block(nn.Module):
    def __init__(self, kernel_size=3):
        super(Constants_Block, self).__init__()
        # The first convolutional block
        self.conv_block1 = ConvolutionalBlock(in_channels=4, out_channels=16, kernel_size=kernel_size,
                                              batch_norm=True, activation='PReLu')
        # The second convolutional block
        self.conv_block2 = ConvolutionalBlock(in_channels=16, out_channels=16, kernel_size=kernel_size,
                                              batch_norm=True, activation=None)
    def forward(self, input):
        output = self.conv_block1(input) 
        output = self.conv_block2(output)
        return output
    
class Connect(nn.Module):
    #连接模块
    def __init__(self):
        super(Connect, self).__init__()
    def forward(self,x,feature_map):
        batch=x.shape[0]
        channel=feature_map.shape[1]
        row=feature_map.shape[2]
        col=feature_map.shape[3]
        feature_map=feature_map.expand(batch,channel,row,col)
        connected_features = torch.cat((x, feature_map), dim=1)
        return connected_features
    
class ChannelAttention(nn.Module):
    def __init__(self, num_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(num_channels, num_channels // reduction_ratio, 1, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv2d(num_channels // reduction_ratio, num_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return x * self.sigmoid(out)
    
class SRResNet(nn.Module):
    def __init__(self, large_kernel_size=9, small_kernel_size=3, n_channels=64, n_blocks=16, scaling_factor=2,activation='Tanh'):
        super(SRResNet, self).__init__()
        # The first convolutional block
        self.conv_block1 = ConvolutionalBlock(in_channels=1, out_channels=n_channels, kernel_size=large_kernel_size,
                                              batch_norm=False, activation='PReLu')

        # A sequence of n_blocks residual blocks, each containing a skip-connection across the block
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(kernel_size=small_kernel_size, n_channels=n_channels) for i in range(n_blocks)])

        # Another convolutional block
        self.conv_block2 = ConvolutionalBlock(in_channels=n_channels, out_channels=n_channels,
                                              kernel_size=small_kernel_size,
                                              batch_norm=True, activation=None)

        # Upscaling is done by sub-pixel convolution, with each such block upscaling by a factor of 2
        n_subpixel_convolution_blocks = int(math.log2(scaling_factor))
        self.subpixel_convolutional_blocks = nn.Sequential(
            *[SubPixelConvolutionalBlock(kernel_size=small_kernel_size, n_channels=n_channels, scaling_factor=2) for i
              in range(n_subpixel_convolution_blocks)])
        # constants residual_blocks
        self.constants_blocks = nn.Sequential(
            *[Constants_Block(kernel_size=small_kernel_size) for i in range(1)])
        
        # The last convolutional block
        self.conv_block3 = ConvolutionalBlock(in_channels=n_channels, out_channels=1, kernel_size=large_kernel_size,
                                              batch_norm=False, activation=activation)
        
    def forward(self, lr_imgs,constants=None):
        # 特征提取1
        output = self.conv_block1(lr_imgs) 

        residual = output
        # 特征提取2 
        output = self.residual_blocks(output)  
        # 特征提取3
        output = self.conv_block2(output) 

        output = output + residual  
        # 子像素卷积
        output = self.subpixel_convolutional_blocks(output) 

        # 回归输出
        sr_imgs = self.conv_block3(output)

        return sr_imgs

if __name__ == '__main__':
    device = torch.device("cuda:5")

    # torch.cuda.synchronize()
    initial_memory = torch.cuda.memory_allocated(device)

    x=torch.randn(2,1,100,140).to(device)
    net=SRResNet().to(device)
    output = net(x)
    
    # torch.cuda.synchronize()
    final_memory = torch.cuda.memory_allocated(device)
    print("输入形状:", x.shape)
    print("输出形状:", output.shape)
    print(f"模型使用的内存: {(final_memory - initial_memory) / (1024 ** 2):.2f} MB")
    print("参数数量: ", sum(p.numel() for p in net.parameters()))
    
    