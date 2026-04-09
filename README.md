如何制作使用WGAN-GP-1D轴承振动数据样本生成方法
以下文章代码仅供参考。
@[toc]

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5e785aca21ca4af19278f389161895e2.png)


WGAN-GP-1D轴承振动数据样本生成方法，西储大学数据集为例，可替换自己的数据。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5a6d5bd01a4b4f71b33a3330a13d2837.png)

包含训练过程的代码train_gan和
基于训练好的权重参数文件进行测试的代码generate_gan。

，WGAN-GP网络可更换为DCGAN、WGAN、LSGAN、SNGAN等。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/42c3aec7c83d4b998f7fdbf97afd8396.png)
实现基于WGAN-GP的1D轴承振动数据样本生成方法，我们可以使用Python和深度学习库PyTorch。以下是一个详细的示例代码，包括训练过程（`train_gan.py`）和基于训练好的权重参数文件进行测试的代码（`generate_gan.py`）。将使用西储大学的数据集作为示例。
、
以下文章及代码仅供参考。
### 环境设置
确保你已经安装了以下依赖：
```bash
pip install torch torchvision numpy scipy matplotlib
```

### 数据预处理
首先，我们需要对数据进行预处理。假设你的数据集已经保存为`.mat`文件，并且已经加载到了一个列表中。

#### `preprocess_for_wgan.py`
```python
import scipy.io as sio
import numpy as np

def load_data(file_path):
    """
    Load data from .mat file.
    """
    data = sio.loadmat(file_path)
    return data['DE_time']

def preprocess_data(data, imbalance_ratio=100):
    """
    Preprocess the data for WGAN-GP.
    """
    # Normalize the data
    data = (data - np.min(data)) / (np.max(data) - np.min(data))
    
    # Create imbalanced dataset
    if imbalance_ratio > 1:
        normal_data = data[:int(len(data) / imbalance_ratio)]
        fault_data = data[int(len(data) / imbalance_ratio):]
        data = np.concatenate([normal_data, fault_data])
    
    return data

# Example usage
file_path = 'path/to/your/data.mat'
data = load_data(file_path)
processed_data = preprocess_data(data, imbalance_ratio=100)
```

### 训练过程
接下来是训练过程的代码。

#### `train_gan.py`
```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt

class Generator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

def gradient_penalty(real_samples, fake_samples, discriminator):
    """Calculates the gradient penalty."""
    alpha = torch.rand(real_samples.size(0), 1)
    alpha = alpha.expand_as(real_samples).cuda()

    interpolates = alpha * real_samples + ((1 - alpha) * fake_samples)
    interpolates = interpolates.cuda().requires_grad_(True)

    d_interpolates = discriminator(interpolates)

    gradients = torch.autograd.grad(
        outputs=d_interpolates, inputs=interpolates,
        grad_outputs=torch.ones(d_interpolates.size()).cuda(),
        create_graph=True, retain_graph=True, only_inputs=True)[0]

    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty

def train_gan(data, epochs=100, batch_size=64, lr=0.0001, lambda_gp=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Data preprocessing
    data = torch.tensor(data, dtype=torch.float32).to(device)
    dataset = TensorDataset(data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize generator and discriminator
    input_dim = 100  # Latent space dimension
    output_dim = data.shape[1]  # Output dimension (same as data dimension)
    generator = Generator(input_dim, output_dim).to(device)
    discriminator = Discriminator(output_dim).to(device)
    
    # Optimizers
    optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    
    for epoch in range(epochs):
        for i, (real_samples,) in enumerate(dataloader):
            # Train Discriminator
            real_samples = real_samples.to(device)
            z = torch.randn(batch_size, input_dim).to(device)
            fake_samples = generator(z)
            
            real_loss = -torch.mean(discriminator(real_samples))
            fake_loss = torch.mean(discriminator(fake_samples))
            gp = gradient_penalty(real_samples, fake_samples, discriminator)
            d_loss = real_loss + fake_loss + lambda_gp * gp
            
            optimizer_D.zero_grad()
            d_loss.backward(retain_graph=True)
            optimizer_D.step()
            
            # Train Generator
            z = torch.randn(batch_size, input_dim).to(device)
            fake_samples = generator(z)
            g_loss = -torch.mean(discriminator(fake_samples))
            
            optimizer_G.zero_grad()
            g_loss.backward()
            optimizer_G.step()
        
        print(f'Epoch [{epoch+1}/{epochs}], D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}')
    
    # Save the trained models
    torch.save(generator.state_dict(), 'generator.pth')
    torch.save(discriminator.state_dict(), 'discriminator.pth')

if __name__ == "__main__":
    file_path = 'path/to/your/data.mat'
    data = preprocess_data(load_data(file_path), imbalance_ratio=100)
    train_gan(data, epochs=100, batch_size=64, lr=0.0001, lambda_gp=10)
```

### 测试过程
接下来是基于训练好的权重参数文件进行测试的代码。

#### `generate_gan.py`
```python
import torch
import numpy as np
import matplotlib.pyplot as plt

class Generator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)

def generate_gan(num_samples=100, checkpoint='generator.pth'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load the trained generator model
    input_dim = 100  # Latent space dimension
    output_dim = 1024  # Output dimension (same as data dimension)
    generator = Generator(input_dim, output_dim).to(device)
    generator.load_state_dict(torch.load(checkpoint))
    generator.eval()
    
    # Generate samples
    z = torch.randn(num_samples, input_dim).to(device)
    generated_samples = generator(z).detach().cpu().numpy()
    
    # Plot the generated samples
    plt.figure(figsize=(10, 6))
    plt.plot(generated_samples[0], label='Generated Sample')
    plt.title('Generated Bearing Vibration Data')
    plt.xlabel('Time')
    plt.ylabel('Vibration Amplitude')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    generate_gan(num_samples=100, checkpoint='generator.pth')
```

该系统可以使用WGAN-GP（或可选的DCGAN、WGAN、LSGAN、SNGAN等）生成指定类型的故障轴承振动数据，并能够根据不平衡比率调整生成的数据集，以下是详细的示例代码。将分别提供训练过程(`train_gan.py`)和基于训练好的权重参数文件进行测试的代码(`generate_gan.py`)。

### 环境设置
确保你已经安装了必要的库：
```bash
pip install torch torchvision numpy scipy matplotlib
```

### 数据预处理
首先，我们需要对西储大学的轴承振动数据进行加载和预处理。这里假设你的数据是以`.mat`格式存储的。

#### `preprocess_data.py`
```python
import scipy.io as sio
import numpy as np

def load_and_preprocess_data(file_path, fault_type='DE_time', imbalance_ratio=100):
    """
    Load and preprocess the bearing vibration data.
    
    :param file_path: Path to the .mat file containing the dataset.
    :param fault_type: The type of fault to extract from the dataset (e.g., 'DE_time').
    :param imbalance_ratio: Ratio for creating imbalanced dataset.
    :return: Preprocessed data.
    """
    # Load data
    data = sio.loadmat(file_path)
    data = data[fault_type].flatten()
    
    # Normalize data
    data = (data - np.min(data)) / (np.max(data) - np.min(data))
    
    # Create an imbalanced dataset if needed
    if imbalance_ratio > 1:
        split_point = len(data) // imbalance_ratio
        normal_data = data[:split_point]
        fault_data = data[split_point:]
        data = np.concatenate([normal_data, fault_data])
    
    return data
```

### 训练过程 (`train_gan.py`)

#### WGAN-GP版本
```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from preprocess_data import load_and_preprocess_data

class Generator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)

class Critic(nn.Module):  # In WGAN-GP, discriminator is referred to as critic
    def __init__(self, input_dim):
        super(Critic, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.model(x)

def train_wgan_gp(data, epochs=100, batch_size=64, lr=1e-4, lambda_gp=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Prepare data
    data = torch.tensor(data, dtype=torch.float32).to(device)
    dataset = TensorDataset(data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize generator and critic
    input_dim = 100  # Latent space dimension
    output_dim = data.shape[1]  # Output dimension (same as data dimension)
    generator = Generator(input_dim, output_dim).to(device)
    critic = Critic(output_dim).to(device)
    
    # Optimizers
    optimizer_G = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.9))
    optimizer_C = torch.optim.Adam(critic.parameters(), lr=lr, betas=(0.5, 0.9))
    
    for epoch in range(epochs):
        for i, (real_samples,) in enumerate(dataloader):
            # Train Critic
            real_samples = real_samples.to(device)
            z = torch.randn(batch_size, input_dim, device=device)
            fake_samples = generator(z)
            
            gp = compute_gradient_penalty(critic, real_samples.data, fake_samples.data)
            critic_loss = -(torch.mean(critic(real_samples)) - torch.mean(critic(fake_samples))) + lambda_gp * gp
            
            optimizer_C.zero_grad()
            critic_loss.backward(retain_graph=True)
            optimizer_C.step()
            
            # Train Generator every n_critic steps
            if i % 5 == 0:
                fake_samples = generator(z)
                generator_loss = -torch.mean(critic(fake_samples))
                
                optimizer_G.zero_grad()
                generator_loss.backward()
                optimizer_G.step()
        
        print(f'Epoch [{epoch+1}/{epochs}], C Loss: {critic_loss.item():.4f}, G Loss: {generator_loss.item():.4f}')
    
    torch.save(generator.state_dict(), 'wgan_gp_generator.pth')

def compute_gradient_penalty(critic, real_samples, fake_samples):
    """Calculates the gradient penalty."""
    alpha = torch.rand(real_samples.size(0), 1).to(real_samples.device)
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = critic(interpolates)
    fake = torch.ones(d_interpolates.size()).to(real_samples.device)
    gradients = torch.autograd.grad(outputs=d_interpolates,
                                     inputs=interpolates,
                                     grad_outputs=fake,
                                     create_graph=True,
                                     retain_graph=True,
                                     only_inputs=True)[0]
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty

if __name__ == "__main__":
    file_path = 'path/to/your/data.mat'
    data = load_and_preprocess_data(file_path, imbalance_ratio=100)
    train_wgan_gp(data, epochs=100, batch_size=64, lr=1e-4, lambda_gp=10)
```

### 测试过程 (`generate_gan.py`)
```python
import torch
import matplotlib.pyplot as plt
from Generator import Generator  # Assuming you have saved the Generator class definition in a separate file

def generate_samples(checkpoint='wgan_gp_generator.pth', num_samples=100, input_dim=100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load the trained generator model
    output_dim = 1024  # Example output dimension, should match your actual data dimension
    generator = Generator(input_dim, output_dim).to(device)
    generator.load_state_dict(torch.load(checkpoint))
    generator.eval()
    
    # Generate samples
    z = torch.randn(num_samples, input_dim, device=device)
    generated_samples = generator(z).detach().cpu().numpy()
    
    # Plot the first generated sample
    plt.figure(figsize=(10, 6))
    plt.plot(generated_samples[0], label='Generated Sample')
    plt.title('Generated Bearing Vibration Data')
    plt.xlabel('Time')
    plt.ylabel('Vibration Amplitude')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    generate_samples(num_samples=100, checkpoint='wgan_gp_generator.pth')
```

同学呀，你可长点心吧，上述代码中的网络结构（例如层数、每层神经元的数量等）可以根据实际需求进行调整。此外，对于不同的GAN变体（如DCGAN、WGAN、LSGAN、SNGAN），同学你呀需要调整损失函数以及可能的网络架构以适应特定模型的要求。这些变化主要集中在`Generator`和`Critic`（或`Discriminator`）类的定义及其相应的训练过程中。
