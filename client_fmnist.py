# Name: Alhagie Boye
# Course: csc4611
# Lab: Conclusion of the MLP from Scratch Library: Training and Testing on Fashion-MNIST and CIFAR-10
# Credit: Dr Yodder

import torch
import numpy as np # For loading cached datasets
import matplotlib.pyplot as plt
import torchvision # For loading initial datasets
import time
import warnings
import os.path
from layers import Input, Linear, ReLU, MSELoss, Layer
from network import Network;
import layers

# With this block, we don't need to set device=DEVICE for every tensor.
# But you will still need to avoid accidentally getting int types instead of floating-point types.
torch.set_default_dtype(torch.float32)
if torch.cuda.is_available():
     torch.set_default_device(0)
     print("Running on the GPU")
else:
     print("Running on the CPU")

def create_linear_training_data():
    """
    This method simply rotates points in a 2D space.
    Be sure to use MSE in the place of the final softmax layer before testing on this
    data!
    :return: (x,y) the dataset. x is a numpy array where columns are training samples and
             y is a numpy array where columns are one-hot labels for the training sample.
    """
    x = torch.randn((2, TRAINING_POINTS))
    x1 = x[0:1, :].clone()
    x2 = x[1:2, :]
    y = torch.cat((-x2, x1), axis=0)
    return x, y


def create_folded_training_data():
    """
    This method introduces a single non-linear fold into the sort of data created by create_linear_training_data. Be sure to REMOVE the final softmax layer before testing on this data!
    Be sure to use MSE in the place of the final softmax layer before testing on this
    data!
    :return: (x,y) the dataset. x is a torch tensor where columns are training samples and
             y is a torch tensor where columns are one-hot labels for the training sample.
    """
    x = torch.randn((2, TRAINING_POINTS))
    x1 = x[0:1, :].clone()
    x2 = x[1:2, :]
    x2 *= 2 * ((x2 > 0).float() - 0.5)
    y = torch.cat((-x2, x1), axis=0)
    return x, y


def create_square():
    """
    This is a square example in which the challenge is to determine
    if the points are inside or outside of a square in 2d space.
    insideness is true if the points are inside the square.
    :return: (points, insideness) the dataset. points is a 2xN array of points and insideness is true if the point is inside the square.
    """
    win_x = [2,2,3,3]
    win_y = [1,2,2,1]
    win = torch.tensor([win_x,win_y],dtype=torch.float32)
    win_rot = torch.cat((win[:,1:],win[:,0:1]),axis=1)
    t = win_rot - win # edges tangent along side of poly
    rotation = torch.tensor([[0, 1],[-1,0]],dtype=torch.float32)
    normal = rotation @ t # normal vectors to each side of poly
        # torch.matmul(rotation,t) # Same thing

    points = torch.rand((2,2000),dtype = torch.float32)
    points = 4*points

    vectors = points[:,np.newaxis,:] - win[:,:,np.newaxis] # reshape to fill origin
    insideness = (normal[:,:,np.newaxis] * vectors).sum(axis=0)
    insideness = insideness.T
    insideness = insideness > 0
    insideness = insideness.all(axis=1)
    return points, insideness


def load_dataset_flattened(train=True,dataset='Fashion-MNIST',download=False):
    """
    :param train: True for training, False for testing
    :param dataset: 'Fashion-MNIST', 'CIFAR-10', or 'CIFAR-100'
    :param download: True to download. Keep to false afterwords to avoid unneeded downloads.
    :return: (x,y) the dataset. x is a torch tensor where columns are training samples and
             y is a torch tensor where columns are one-hot labels for the training sample.
    """
    if dataset == 'Fashion-MNIST':
        if train:
            path = FASHION_MNIST_TRAINING
        else:
            path = FASHION_MNIST_TESTING
        num_labels = 10
    elif dataset == 'CIFAR-10':
        if train:
            path = CIFAR10_TRAINING
        else:
            path = CIFAR10_TESTING
        num_labels = 10
    elif dataset == 'CIFAR-100':
        if train:
            path = CIFAR100_TRAINING
        else:
            path = CIFAR100_TESTING
        num_labels = 100
    else:
        raise ValueError('Unknown dataset: '+str(dataset))

    if os.path.isfile(path):
        print('Loading cached flattened data for',dataset,'training' if train else 'testing')
        data = np.load(path)
        x = torch.tensor(data['x'],dtype=torch.float32)
        y = torch.tensor(data['y'],dtype=torch.float32)
        pass
    else:
        class ToTorch(object):
            """Like ToTensor, only redefined by us for 'historical reasons'"""

            def __call__(self, pic):
                return torchvision.transforms.functional.to_tensor(pic)

        if dataset == 'Fashion-MNIST':
            data = torchvision.datasets.FashionMNIST(
                root=DATA_ROOT, train=train, transform=ToTorch(), download=download)
        elif dataset == 'CIFAR-10':
            data = torchvision.datasets.CIFAR10(
                root=DATA_ROOT, train=train, transform=ToTorch(), download=download)
        elif dataset == 'CIFAR-100':
            data = torchvision.datasets.CIFAR100(
                root=DATA_ROOT, train=train, transform=ToTorch(), download=download)
        else:
            raise ValueError('This code should be unreachable because of a previous check.')
        x = torch.zeros((len(data[0][0].flatten()), len(data)),dtype=torch.float32)
        for index, image in enumerate(data):
            x[:, index] = data[index][0].flatten()
        labels = torch.tensor([sample[1] for sample in data])
        y = torch.zeros((num_labels, len(labels)), dtype=torch.float32)
        y[labels, torch.arange(len(labels))] = 1
        np.savez(path, x=x.numpy(), y=y.numpy())
    return x, y

class Timer(object):
    def __init__(self, name=None, filename=None):
        self.name = name
        self.filename = filename

    def __enter__(self):
        self.tstart = time.time()

    def __exit__(self, type, value, traceback):
        message = 'Elapsed: %.2f seconds' % (time.time() - self.tstart)
        if self.name:
            message = '[%s] ' % self.name + message
        print(message)
        if self.filename:
            with open(self.filename,'a') as file:
                print(str(datetime.datetime.now())+": ",message,file=file)


TRAINING_POINTS = 3000

DATA_ROOT = '/data/csc4611/data/'
FASHION_MNIST_TRAINING = '/data/csc4611/data/fashion_mnist_flattened_training.npz'
FASHION_MNIST_TESTING = '/data/csc4611/data/fashion_mnist_flattened_testing.npz'
CIFAR10_TRAINING = '/data/csc4611/data/cifar10_flattened_training.npz'
CIFAR10_TESTING = '/data/csc4611/data/cifar10_flattened_testing.npz'
CIFAR100_TRAINING = '/data/csc4611/data/cifar100_flattened_training.npz'
CIFAR100_TESTING = '/data/csc4611/data/cifar100_flattened_testing.npz'

x_train, y_train = load_dataset_flattened(train=True, dataset='Fashion-MNIST')
x_test, y_test = load_dataset_flattened(train=False, dataset='Fashion-MNIST')

x_train, y_train = x_train.T, y_train.T
x_test, y_test = x_test.T, y_test.T

input_size = x_train.shape[1]
output_size = y_train.shape[1]

print(input_size)
print(output_size)


if __name__ == '__main__':
    with Timer('Total time'):

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        x_train, y_train = load_dataset_flattened(train=True, dataset='Fashion-MNIST')
        x_test, y_test = load_dataset_flattened(train=False, dataset='Fashion-MNIST')
        x_train = x_train.T
        y_train = y_train.T
        x_test = x_test.T
        y_test = y_test.T

        input_size = x_train.shape[1]     
        output_size = y_train.shape[1]     
        hidden1 = 256
        hidden2 = 128
        lr = 0.005
        epochs = 20
        batch_size = 64

        # My Network
        input_layer = Input((batch_size, input_size), None)

        # 1st hidden layer
        w1 = Layer((input_size, hidden1), torch.randn(input_size, hidden1, device=device) * 0.01, train=True)
        b1 = Layer((1, hidden1), torch.zeros(1, hidden1, device=device), train=True)
        linear1 = Linear((batch_size, hidden1), (batch_size, input_size), input_layer, w1, b1)
        relu1 = ReLU((batch_size, hidden1), linear1)

        # 2nd hidden layer
        w2 = Layer((hidden1, hidden2), torch.randn(hidden1, hidden2, device=device) * 0.01, train=True)
        b2 = Layer((1, hidden2), torch.zeros(1, hidden2, device=device), train=True)
        linear2 = Linear((batch_size, hidden2), (batch_size, hidden1), relu1, w2, b2)
        relu2 = ReLU((batch_size, hidden2), linear2)

        # Output layer
        w3 = Layer((hidden2, output_size), torch.randn(hidden2, output_size, device=device) * 0.01, train=True)
        b3 = Layer((1, output_size), torch.zeros(1, output_size, device=device), train=True)
        linear3 = Linear((batch_size, output_size), (batch_size, hidden2), relu2, w3, b3)

        # Loss
        target_layer = Input((batch_size, output_size), None)
        loss_layer = MSELoss(linear3)
        loss_layer.set_target(target_layer)

        net = Network()
        net.set_input(input_layer)
        net.set_loss(loss_layer)
        for param in [w1, b1, w2, b2, w3, b3]:
            net.add_parameter(param)
        for layer in [linear1, relu1, linear2, relu2, linear3, loss_layer]:
            net.add_layer(layer)

        # store model matrics
        train_losses = []
        test_losses = []
        train_accuracies = []
        test_accuracies = []

        # Training 
        with Timer('Training time'):
            for epoch in range(epochs):
                perm = torch.randperm(x_train.shape[0])
                total_loss = 0
                correct = 0

                for i in range(0, x_train.shape[0], batch_size):
                    batch_idx = perm[i:i + batch_size]
                    if batch_idx.shape[0] < batch_size:
                        continue
                    xb = x_train[batch_idx].to(device)
                    yb = y_train[batch_idx].to(device)

                    input_layer.set(xb)
                    target_layer.set(yb)

                    net.forward()
                    net.backward()
                    net.step(lr)

                    total_loss += loss_layer.outputs.item()
                    preds = torch.argmax(linear3.outputs, dim=1)
                    labels = torch.argmax(yb, dim=1)
                    correct += (preds == labels).sum().item()

                train_losses.append(total_loss / (x_train.shape[0] // batch_size))
                train_accuracies.append(correct / x_train.shape[0])

                # Evaluate  -- ClaudeAI
                with torch.no_grad():
                    total_loss = 0
                    correct = 0
                    for i in range(0, x_test.shape[0], batch_size):
                        xb = x_test[i:i + batch_size].to(device)
                        yb = y_test[i:i + batch_size].to(device)
                        if xb.shape[0] < batch_size:
                            continue
                        input_layer.set(xb)
                        target_layer.set(yb)
                        net.forward()
                        total_loss += loss_layer.outputs.item()
                        preds = torch.argmax(linear3.outputs, dim=1)
                        labels = torch.argmax(yb, dim=1)
                        correct += (preds == labels).sum().item()

                    test_losses.append(total_loss / (x_test.shape[0] // batch_size))
                    test_accuracies.append(correct / x_test.shape[0])

                print(f"Epoch {epoch + 1}/{epochs} - "
                      f"Train Loss: {train_losses[-1]:.4f}, Train Acc: {train_accuracies[-1]:.4f}, "
                      f"Test Loss: {test_losses[-1]:.4f}, Test Acc: {test_accuracies[-1]:.4f}")

        print("\nFinal Test Accuracy:", test_accuracies[-1])


    # Lets plot matrics
    epochs = list(range(1, len(train_losses) + 1))

    # 1. Training Loss
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label='Training Loss', linestyle='--', marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Fashion-MNIST Training Loss vs Epochs')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fashion_mnist_train_loss.png")

    # 2. Test Loss
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, test_losses, label='Test Loss', linestyle='--', marker='o', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Fashion-MNIST Test Loss vs Epochs')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fashion_mnist_test_loss.png")

    # 3. Training Accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accuracies, label='Training Accuracy', linestyle='--', marker='o', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Fashion-MNIST Training Accuracy vs Epochs')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fashion_mnist_train_accuracy.png")

    # 4. Test Accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, test_accuracies, label='Test Accuracy', linestyle='--', marker='o', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Fashion-MNIST Test Accuracy vs Epochs')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fashion_mnist_test_accuracy.png")




