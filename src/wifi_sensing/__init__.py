"""wifi_sensing -- WiFi Channel State Information sensing, built from first principles.

Package layout (textbook Listing 3.3):

    sim/        OFDM simulator, multipath channel, geometry, impairments, array data
    sanitize/   phase correction: linear detrending, conjugate multiplication, CSI ratio
    features/   resampling, Hampel, static removal, filters, STFT, Doppler, features
    array/      steering vectors, MUSIC, spatial smoothing, SpotFi
    models/     classifiers and honest evaluation splits
    io/         dataset and capture readers -- the ONLY hardware-aware layer

Array convention used everywhere outside io/:

    csi        complex ndarray, shape (T, K, M) = (packets, subcarriers, antennas)
    timestamps float ndarray, shape (T,), seconds
"""

__version__ = "0.1.0"
