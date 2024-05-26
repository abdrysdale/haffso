"""Tests for Neural Network Classes"""

#! /usr/bin/env python3

# Python Imports
import os
import sys

# Module imports
import torch
from loguru import logger
from tinytorchtest import tinytorchtest as ttt

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso


def test_weightedsum():

    wsum = haffso.nn.network.WeightedSum()

    for vshape in (((2), 2, 3), (2, 3, 4), (2, 3, 4, 5)):
        assert wsum(torch.ones(vshape), torch.ones(vshape)).shape == vshape


def test_gcn():
    # Sets up a graph and data
    #       __1__
    # __0__/
    #      \__2__ __3__ __4__
    #
    in_features = 10
    out_features = 5
    num_nodes = 5

    adj = torch.rand((num_nodes, num_nodes))
    feat = torch.rand((num_nodes, in_features))
    out = torch.rand((num_nodes, out_features))
    batch = ((feat, adj), out)

    # Sets up data and model
    model = haffso.nn.network.GCN(in_features, out_features)

    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters())

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )


def test_vgae():
    ### Tests Variational Graph Auto-Encoder ###

    patient_dirs = ["tests/test_data/patient_0001"]
    index_col = "Vessel"
    daughter_cols = ["Daughter 1", "Daughter 2", "Daughter 3"]
    weight_col = "Length (cm)"
    mesh_cols = ["Initial radius (cm)", "Final radius (cm)", "R", "C"]
    num_features = len(mesh_cols)

    # Data
    data = haffso.nn.dataset.GraphData(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=weight_col,
        mesh_cols=mesh_cols,
    )
    batch = next(iter(torch.utils.data.DataLoader(data, batch_size=1, shuffle=False)))

    # Model
    model = haffso.nn.network.VGAE(
        num_features,
        num_features // 2,
        num_features,
        dropout=0,
        mode="auto",
    )

    # Optimiser
    optim = torch.optim.Adam(model.parameters(), lr=0.01)

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        haffso.nn.loss.vgae_loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )

    ### Tests Sparse Variational Graph Auto-Encoder ###

    patient_dirs = ["tests/test_data/patient_0001"]
    index_col = "Vessel"
    daughter_cols = ["Daughter 1", "Daughter 2", "Daughter 3"]
    weight_col = "Length (cm)"
    mesh_cols = ["Initial radius (cm)", "Final radius (cm)", "R", "C"]
    num_features = len(mesh_cols)

    # Data
    data = haffso.nn.dataset.GraphData(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=weight_col,
        mesh_cols=mesh_cols,
    )
    batch = next(iter(torch.utils.data.DataLoader(data, batch_size=1, shuffle=False)))

    # Model
    model = haffso.nn.network.SparseVGAE(
        num_features,  # Input layer
        num_features // 2,  # Hidden layer 1
        num_features // 4,  # Hidden layer 2
        batch[0][0].shape[-2],  # Number of nodes
        dropout=0,
        mode="auto",
    )

    # Optimiser
    optim = torch.optim.Adam(model.parameters(), lr=0.01)

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        haffso.nn.loss.vgae_loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )


def test_dgcn():
    """Tests deep graph convolutional network"""

    patient_dirs = ["tests/test_data/patient_0001"]
    index_col = "Vessel"
    daughter_cols = ["Daughter 1", "Daughter 2", "Daughter 3"]
    weight_col = "Length (cm)"
    mesh_cols = ["Initial radius (cm)", "Final radius (cm)", "R", "C"]
    fields = [
        "youngs_mod",
        "bpm",
        "vessel_length_scale",
        "pres_sys",
    ]
    channels = [len(mesh_cols) + len(fields), 3, 2, 1]

    # Data
    data = haffso.nn.dataset.GraphPressureIndex(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=weight_col,
        mesh_cols=mesh_cols,
        fields=fields,
        device="cpu",
    )
    batch = next(iter(torch.utils.data.DataLoader(data, batch_size=1, shuffle=False)))

    # Model
    model = haffso.nn.network.DGCN(
        channels,
        activation=torch.nn.functional.relu,
        dropout=0,
        device="cpu",
    )

    # Optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters(), lr=0.01)

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )


def test_gresnet():
    """Tests residual graph convolutional neural network"""

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info(f"Running tests on {device}")

    # Standard network

    patient_dirs = ["tests/test_data/patient_0001"]
    index_col = "Vessel"
    daughter_cols = ["Daughter 1", "Daughter 2", "Daughter 3"]
    weight_col = "Length (cm)"
    mesh_cols = ["Initial radius (cm)", "Final radius (cm)", "R", "C"]
    fields = [
        "youngs_mod",
        "bpm",
        "vessel_length_scale",
        "pres_sys",
    ]
    block_size = 3
    channels = [
        [*[len(mesh_cols) + len(fields)] * block_size, 3],
        [*[3] * block_size, 2],
        [*[2] * block_size, 1],
    ]

    # Data
    data = haffso.nn.dataset.GraphPressureIndex(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=weight_col,
        mesh_cols=mesh_cols,
        fields=fields,
        device=device,
    )
    batch = next(iter(torch.utils.data.DataLoader(data, batch_size=1, shuffle=False)))

    # Model
    model = haffso.nn.network.GRESNet(
        channels,
        activation=torch.nn.functional.relu,
        dropout=0,
        device=device,
    )

    # Optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters(), lr=0.01)

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device=device,
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
        test_gpu_available=torch.cuda.is_available(),
    )

    # Tests initial linear network

    # Updates channels
    channels = [
        [*[4] * block_size, 3],
        [*[3] * block_size, 2],
        [*[2] * block_size, 1],
    ]

    # Models
    model = haffso.nn.network.GRESNet(
        channels,
        lin_init=int(len(mesh_cols) + len(fields)),
        activation=torch.nn.functional.relu,
        dropout=0,
        device=device,
    )

    # Optimiser
    optim = torch.optim.Adam(model.parameters(), lr=0.01)

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device=device,
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
        test_gpu_available=torch.cuda.is_available(),
    )

    # Tests final linear network

    # Updates channels
    channels = [
        [*[4] * block_size],
        [*[4] * block_size],
        [*[4] * block_size],
    ]

    # Models
    model = haffso.nn.network.GRESNet(
        channels,
        lin_init=int(len(mesh_cols) + len(fields)),
        lin_fin=1,
        activation=torch.nn.functional.relu,
        dropout=0,
        device=device,
    )

    # Optimiser
    optim = torch.optim.Adam(model.parameters(), lr=0.01)

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device=device,
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
        test_gpu_available=torch.cuda.is_available(),
    )

    # Single vessel
    vessel = 2
    channels = [
        [*[len(mesh_cols) + len(fields)] * block_size, 3],
        [*[3] * block_size, 2],
        [*[2] * block_size, 1],
    ]

    # Data
    data = haffso.nn.dataset.GraphPressureIndex(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=weight_col,
        mesh_cols=mesh_cols,
        fields=fields,
        vessel=vessel,
        device=device,
    )
    batch = next(iter(torch.utils.data.DataLoader(data, batch_size=1, shuffle=False)))

    # Model
    model = haffso.nn.network.GRESNet(
        channels,
        activation=torch.nn.functional.relu,
        dropout=0,
        vessel=vessel,
        device=device,
    )

    # Optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters(), lr=0.01)

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device=device,
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
        test_gpu_available=torch.cuda.is_available(),
    )
    assert model(*batch[0]).shape == batch[1].shape

    # Model
    model = haffso.nn.network.GRESNet(
        channels,
        activation=torch.nn.functional.relu,
        dropout=0,
        vessel=vessel,
        vessel_lin=4,
        device=device,
    )

    # Optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters(), lr=0.01)

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device=device,
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
        test_gpu_available=torch.cuda.is_available(),
    )
    assert model(*batch[0]).shape == batch[1].shape

    # Tests the global feature linear network

    # Updates channels
    mesh_cols = ["Length (cm)", "Initial radius (cm)", "Final radius (cm)", "R", "C"]
    data = haffso.nn.dataset.GraphPressureIndex(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=None,
        mesh_cols=mesh_cols,
        fields=fields,
        device=device,
    )
    batch = next(iter(torch.utils.data.DataLoader(data, batch_size=1, shuffle=False)))

    channels = [
        [*[len(mesh_cols)] * block_size],
        [*[len(mesh_cols)] * block_size],
        [*[len(mesh_cols)] * block_size],
    ]

    # Models
    model = haffso.nn.network.GRESNet(
        channels,
        lin_fin=[int(len(mesh_cols) + len(fields)), 1],
        global_layers=[len(fields)] * 3,
        activation=torch.nn.functional.relu,
        dropout=0,
        device=device,
    )

    # Optimiser
    optim = torch.optim.Adam(model.parameters(), lr=0.01)

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device=device,
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
        test_gpu_available=torch.cuda.is_available(),
    )

    # Tests the gated mechanism for terminal vessels

    # Updates channels
    mesh_cols = ["Length (cm)", "Initial radius (cm)", "Final radius (cm)", "R", "C"]
    data = haffso.nn.dataset.GraphPressureIndex(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=None,
        mesh_cols=mesh_cols,
        fields=fields,
        device=device,
    )
    batch = next(iter(torch.utils.data.DataLoader(data, batch_size=1, shuffle=False)))

    channels = [
        [*[len(mesh_cols) - 2] * block_size],
        [*[len(mesh_cols) - 2] * block_size],
        [*[len(mesh_cols) - 2] * block_size],
    ]

    # Models
    model = haffso.nn.network.GRESNet(
        channels,
        lin_fin=[int(len(mesh_cols) - 2 + len(fields)), 1],
        global_layers=[len(fields)] * 3,
        activation=torch.nn.functional.relu,
        dropout=0,
        device=device,
        num_gates=1,
    )

    # Optimiser
    optim = torch.optim.Adam(model.parameters(), lr=0.01)

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device=device,
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
        test_gpu_available=torch.cuda.is_available(),
    )

    # Tests the attention fusion mechanism for terminal vessels

    # Models
    model = haffso.nn.network.GRESNet(
        channels,
        lin_fin=[int(len(mesh_cols) - 2 + len(fields)), 1],
        global_layers=[len(fields)] * 3,
        activation=torch.nn.functional.relu,
        dropout=0,
        device=device,
        num_gates=2,
    )

    # Optimiser
    optim = torch.optim.Adam(model.parameters(), lr=0.01)

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device=device,
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
        test_gpu_available=torch.cuda.is_available(),
    )


def test_cnn_block():
    # TESTS 1D CNN BLOCK #

    num_samples = 10
    num_features = 64
    num_channels = 8
    out_channels = 16
    kernel_size = 3

    # Data
    data = torch.rand((num_samples, num_channels, num_features))
    targets = torch.rand(
        (num_samples, out_channels, (num_features - (kernel_size - 1)) // kernel_size)
    )
    batch = (data, targets)

    # Model
    model = haffso.nn.network.CNN1DBlock(
        num_channels,
        out_channels,
        kernel_size,
    )

    # Loss and optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters())

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )

    ## Tests with different pooling

    # Data
    pool_kernel_size = 2
    data = torch.rand((num_samples, num_channels, num_features))
    targets = torch.rand(
        (
            num_samples,
            out_channels,
            (num_features - (kernel_size - 1)) // pool_kernel_size,
        )
    )
    batch = (data, targets)

    # Model
    model = haffso.nn.network.CNN1DBlock(
        num_channels,
        out_channels,
        kernel_size,
        pool=torch.nn.AvgPool1d,
        pool_kernel_size=pool_kernel_size,
    )

    # Loss and optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters())

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )

    ## Tests with different kernel_size

    kernel_size = 8

    # Data
    data = torch.rand((num_samples, num_channels, num_features))
    targets = torch.rand(
        (
            num_samples,
            out_channels,
            (num_features - (kernel_size - 1)) // kernel_size,
        )
    )
    batch = (data, targets)

    # Model
    model = haffso.nn.network.CNN1DBlock(
        num_channels,
        out_channels,
        kernel_size,
    )

    # Loss and optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters())

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )


def test_cnn_net():
    # Data
    num_samples = 10
    num_features = 64
    channels = [8, 16, 32]
    kernel_size = 3
    pool_kernel_size = 2

    # Data
    data = torch.rand((num_samples, channels[0], num_features))
    out_features = num_features
    for _ in channels[1:]:
        out_features = (out_features - (kernel_size - 1)) // pool_kernel_size
    targets = torch.rand((num_samples, channels[-1], out_features))
    batch = (data, targets)

    # Model
    model = haffso.nn.network.CNN1DNet(
        channels,
        kernel_size,
        pool_kernel_size=pool_kernel_size,
    )

    # Loss and optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters())

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )


def test_cnn_encoder():
    # Data
    num_samples = 10
    num_features = 64
    channels = [8, 16, 32]
    kernel_size = 3
    pool_kernel_size = 2
    num_target_features = 4

    # Data
    data = torch.rand((num_samples, channels[0], num_features))
    out_features = num_features
    for _ in channels[1:]:
        out_features = (out_features - (kernel_size - 1)) // pool_kernel_size
    out_features *= channels[-1]
    layers = [out_features, num_target_features]
    targets = torch.rand((num_samples, num_target_features))
    batch = (data, targets)

    # Model
    model = haffso.nn.network.CNN1DEncoder(
        channels,
        kernel_size,
        layers,
        pool_kernel_size=pool_kernel_size,
    )

    # Loss and optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters())

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )


def test_cnn_autoencoder():
    # Data
    num_samples = 10
    num_features = 64
    channels = [8, 16, 32, 64, 32, 16, 8]
    kernel_size = 3
    pool_kernel_size = 2
    encoded_size = 0.8

    # Data
    data = torch.rand((num_samples, channels[0], num_features))
    batch = (data, data)

    # Model
    model = haffso.nn.network.CNN1DAutoEncoder(
        channels,
        kernel_size,
        encoded_size,
        num_features * channels[0],
        pool_kernel_size=pool_kernel_size,
    )

    # Loss and optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters())

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )

    ########################
    # Simulate Mesh Output #
    ########################

    # Data
    num_samples = 10
    num_features = 128
    channels = [4, 16, 32, 8]
    kernel_size = 3
    pool_kernel_size = 2
    encoded_size = 0.9

    #######
    # GPU #
    #######
    # Setting to false until local GPU is fixed
    test_gpu = False
    if test_gpu:

        # Data
        data = torch.rand((num_samples, channels[0] * num_features), device="cuda:0")
        batch = (data, data)

        # Model
        model = haffso.nn.network.CNN1DAutoEncoder(
            channels,
            kernel_size,
            encoded_size,
            num_features * channels[0],
            pool_kernel_size=pool_kernel_size,
        )

        # Loss and optimiser
        loss = torch.nn.MSELoss()
        optim = torch.optim.Adam(model.parameters())

        # Tiny test
        test = ttt.TinyTorchTest(
            model,
            loss,
            optim,
            batch,
            device="cuda:0",
            supervised=True,
            seed=42,
        )
        test.test(
            test_vars_change=True,
            test_nan_vals=True,
            test_inf_vals=True,
            test_gpu_available=False,
        )

    #######
    # CPU #
    #######

    # Data
    data = torch.rand((num_samples, channels[0] * num_features), device="cpu")
    batch = (data, data)

    # Model
    model = haffso.nn.network.CNN1DAutoEncoder(
        channels,
        kernel_size,
        encoded_size,
        num_features * channels[0],
        pool_kernel_size=pool_kernel_size,
        device="cpu",
    )

    # Loss and optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters())

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
        test_gpu_available=False,
    )


def test_metanet():
    # Gets some "encoder" paths
    num_encoders = 5
    encoder_layers = [10, 5, 2]
    final_layers = [num_encoders * encoder_layers[-1], 1]

    directory = "/app/tests/test_data/"
    encoder_paths = []
    for i in range(num_encoders):
        encoder = haffso.nn.network.DNN(encoder_layers)
        path = os.path.join(directory, f"model_{i}.pth")
        torch.save(encoder, path)
        encoder_paths.append(path)

    # Sets up the model
    layers = [encoder_paths, *final_layers]
    model = haffso.nn.network.MetaNet(layers)

    # Sets up data
    num_samples = 1
    inputs = [torch.rand((num_samples, encoder_layers[0])) for _ in range(num_encoders)]
    outputs = torch.rand((num_samples, final_layers[-1]))
    batch = (inputs, outputs)

    # Loss and optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters())

    # Tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )


def test_autoencoder_fc():
    # Parameters
    input_size = 10
    encode_size = 5
    num_samples = 3

    # Data
    inputs = torch.rand((num_samples, input_size))
    batch = (inputs, inputs)

    # Network
    layers = list(range(10, 5, -1))
    autoencoder = haffso.nn.network.AutoEncoderFC(layers)

    # Loss and optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(autoencoder.parameters())

    # Tiny test
    test = ttt.TinyTorchTest(
        autoencoder,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )


def test_fourier():
    ### No basis in training ###
    # Gets the dataset
    num_coefs = 4
    patient_dirs = ["/app/tests/test_data/patient_0001"]
    dset = haffso.nn.dataset.FourierPressureData(
        patient_dirs,
        mesh_cols=["Length (cm)", "Initial radius (cm)", "Final radius (cm)", "R", "C"],
        fields=[
            "youngs_mod",
            "fs_a",
            "fs_b",
            "fs_w",
            "bpm",
            "vessel_length_scale",
            "pres_sys",
        ],
        patients_in_RAM=1,
        num_coefs=num_coefs,
    )
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=1,
        shuffle=True,
        num_workers=1,
    )
    batch = list(dataloader)[0]

    # Sets up the neural network
    layers = [dset.get_input_size(), dset.get_input_size(), num_coefs]
    model = haffso.nn.network.FourierNet(layers, use_basis_in_training=False)

    # Now for the loss function and optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters())

    # Run a tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )

    # Tests with training function
    haffso.nn.train.train_model(
        model,
        dataloader,
        criterion=loss,
        learning_rate=1e-2,
        epochs=3,
        tol=0,
        optim=torch.optim.AdamW,
        loss_path="/dev/null",
    )

    ### Using a basis function during training ###
    # In general this isn't a good idea as backprop has to be done through both models

    # Redefines data
    dset = haffso.nn.dataset.FourierPressureData(
        patient_dirs,
        mesh_cols=["Length (cm)", "Initial radius (cm)", "Final radius (cm)", "R", "C"],
        fields=[
            "youngs_mod",
            "fs_a",
            "fs_b",
            "fs_w",
            "bpm",
            "vessel_length_scale",
            "pres_sys",
        ],
        patients_in_RAM=1,
        num_coefs=None,
    )
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=1,
        shuffle=True,
        num_workers=1,
    )
    batch = list(dataloader)[0]

    # Redefines the neural network
    layers = [dset.get_input_size(), dset.get_input_size(), num_coefs]
    model = haffso.nn.network.FourierNet(layers, use_basis_in_training=True)

    # Run a tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        # test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )


if __name__ == "__main__":
    logger.debug("Testing neural network classes...")
    test_weightedsum()
    test_gcn()
    test_vgae()
    test_dgcn()
    test_gresnet()
    test_cnn_block()
    test_cnn_net()
    test_cnn_encoder()
    test_cnn_autoencoder()
    test_autoencoder_fc()
    test_metanet()
    test_fourier()
    logger.info("Neural network classes have all been tested!")
