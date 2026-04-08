from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import List, Sequence


N = 256
Q = 3329
SYM_BYTES = 32
SHARED_SECRET_BYTES = 32
POLY_BYTE_ENCODE_BITS = 12
POLY_BYTES = N * POLY_BYTE_ENCODE_BITS // 8

MONTGOMERY_ZETAS = [
    -1044, -758, -359, -1517, 1493, 1422, 287, 202,
    -171, 622, 1577, 182, 962, -1202, -1474, 1468,
    573, -1325, 264, 383, -829, 1458, -1602, -130,
    -681, 1017, 732, 608, -1542, 411, -205, -1571,
    1223, 652, -552, 1015, -1293, 1491, -282, -1544,
    516, -8, -320, -666, -1618, -1162, 126, 1469,
    -853, -90, -271, 830, 107, -1421, -247, -951,
    -398, 961, -1508, -725, 448, -1065, 677, -1275,
    -1103, 430, 555, 843, -1251, 871, 1550, 105,
    422, 587, 177, -235, -291, -460, 1574, 1653,
    -246, 778, 1159, -147, -777, 1483, -602, 1119,
    -1590, 644, -872, 349, 418, 329, -156, -75,
    817, 1097, 603, 610, 1322, -1285, -1465, 384,
    -1215, -136, 1218, -1335, -874, 220, -1187, -1659,
    -1185, -1530, -1278, 794, -1510, -854, -870, 478,
    -108, -308, 996, 991, 958, -1460, 1522, 1628,
]

MONTGOMERY_INVERSE = 169


def mod_q(value: int) -> int:
    return value % Q


STANDARD_ZETAS = [mod_q(value * MONTGOMERY_INVERSE) for value in MONTGOMERY_ZETAS]
POINTWISE_GAMMAS = [
    STANDARD_ZETAS[64 + (index // 2)] if index % 2 == 0 else mod_q(-STANDARD_ZETAS[64 + (index // 2)])
    for index in range(128)
]
INVERSE_NTT_SCALE = 3303


@dataclass(frozen=True)
class Parameters:
    name: str
    k: int
    eta1: int
    eta2: int
    du: int
    dv: int

    @property
    def poly_vector_bytes(self) -> int:
        return self.k * POLY_BYTES

    @property
    def public_key_bytes(self) -> int:
        return self.poly_vector_bytes + SYM_BYTES

    @property
    def secret_key_bytes(self) -> int:
        return self.poly_vector_bytes

    @property
    def compressed_poly_vector_bytes(self) -> int:
        return self.k * N * self.du // 8

    @property
    def compressed_poly_bytes(self) -> int:
        return N * self.dv // 8

    @property
    def ciphertext_bytes(self) -> int:
        return self.compressed_poly_vector_bytes + self.compressed_poly_bytes

    @property
    def decapsulation_key_bytes(self) -> int:
        return self.secret_key_bytes + self.public_key_bytes + 2 * SYM_BYTES


PARAMETER_SETS = {
    "mlkem512": Parameters("ML-KEM-512", 2, 3, 2, 10, 4),
    "mlkem768": Parameters("ML-KEM-768", 3, 2, 2, 10, 4),
    "mlkem1024": Parameters("ML-KEM-1024", 4, 2, 2, 11, 5),
}


def sha3_256(data: bytes) -> bytes:
    return hashlib.sha3_256(data).digest()


def sha3_512(data: bytes) -> bytes:
    return hashlib.sha3_512(data).digest()


def shake_128(data: bytes, output_length: int) -> bytes:
    return hashlib.shake_128(data).digest(output_length)


def shake_256(data: bytes, output_length: int) -> bytes:
    return hashlib.shake_256(data).digest(output_length)


def positive_representative(value: int) -> int:
    return mod_q(value)


def multiply_mod_q(lhs: int, rhs: int) -> int:
    return mod_q(lhs * rhs)


def compress_coefficient(value: int, bits: int) -> int:
    numerator = (positive_representative(value) << bits) + (Q // 2)
    return (numerator // Q) & ((1 << bits) - 1)


def decompress_coefficient(value: int, bits: int) -> int:
    return mod_q((value * Q + (1 << (bits - 1))) >> bits)


def bit_pack(values: Sequence[int], bits_per_value: int) -> bytes:
    output = bytearray(len(values) * bits_per_value // 8)
    accumulator = 0
    accumulator_bits = 0
    output_index = 0

    for value in values:
        accumulator |= int(value) << accumulator_bits
        accumulator_bits += bits_per_value

        while accumulator_bits >= 8:
            output[output_index] = accumulator & 0xFF
            output_index += 1
            accumulator >>= 8
            accumulator_bits -= 8

    if accumulator_bits > 0 and output_index < len(output):
        output[output_index] = accumulator & 0xFF

    return bytes(output)


def bit_unpack(data: bytes, bits_per_value: int, value_count: int) -> List[int]:
    values: List[int] = []
    accumulator = 0
    accumulator_bits = 0
    input_index = 0
    mask = (1 << bits_per_value) - 1

    while len(values) < value_count:
        while accumulator_bits < bits_per_value and input_index < len(data):
            accumulator |= data[input_index] << accumulator_bits
            input_index += 1
            accumulator_bits += 8

        values.append(accumulator & mask)
        accumulator >>= bits_per_value
        accumulator_bits -= bits_per_value

    return values


@dataclass
class Polynomial:
    coeffs: List[int]

    def __post_init__(self) -> None:
        if len(self.coeffs) != N:
            raise ValueError("Polynomial must have 256 coefficients.")

    def adding(self, other: "Polynomial") -> "Polynomial":
        return Polynomial([mod_q(lhs + rhs) for lhs, rhs in zip(self.coeffs, other.coeffs)])

    def subtracting(self, other: "Polynomial") -> "Polynomial":
        return Polynomial([mod_q(lhs - rhs) for lhs, rhs in zip(self.coeffs, other.coeffs)])

    def reduced(self) -> "Polynomial":
        return Polynomial([mod_q(value) for value in self.coeffs])

    @staticmethod
    def naive_multiply(lhs: "Polynomial", rhs: "Polynomial") -> "Polynomial":
        convolution = [0] * (N * 2)

        for i in range(N):
            lhs_value = positive_representative(lhs.coeffs[i])
            for j in range(N):
                rhs_value = positive_representative(rhs.coeffs[j])
                convolution[i + j] += lhs_value * rhs_value

        for index in range(len(convolution) - 1, N - 1, -1):
            convolution[index - N] -= convolution[index]

        return Polynomial([mod_q(convolution[index]) for index in range(N)])


def message_to_polynomial(message: bytes) -> Polynomial:
    bits = bit_unpack(message, bits_per_value=1, value_count=N)
    return Polynomial([decompress_coefficient(bit, bits=1) for bit in bits])


def polynomial_to_message(polynomial: Polynomial) -> bytes:
    return bit_pack([compress_coefficient(value, bits=1) for value in polynomial.coeffs], bits_per_value=1)


def cbd_polynomial(eta: int, data: bytes) -> Polynomial:
    coefficients = [0] * N
    bit_index = 0

    for index in range(N):
        a = 0
        b = 0

        for _ in range(eta):
            a += (data[bit_index // 8] >> (bit_index % 8)) & 1
            bit_index += 1

        for _ in range(eta):
            b += (data[bit_index // 8] >> (bit_index % 8)) & 1
            bit_index += 1

        coefficients[index] = a - b

    return Polynomial(coefficients)


def sample_polynomial_cbd(eta: int, seed: bytes, nonce: int) -> Polynomial:
    byte_count = eta * N // 4
    return cbd_polynomial(eta, shake_256(seed + bytes([nonce]), byte_count))


def sample_ntt(seed: bytes) -> Polynomial:
    output_length = 672

    while True:
        buffer = shake_128(seed, output_length)
        coefficients: List[int] = []
        index = 0

        while len(coefficients) < N and index + 2 < len(buffer):
            d1 = buffer[index] | ((buffer[index + 1] & 0x0F) << 8)
            d2 = (buffer[index + 1] >> 4) | (buffer[index + 2] << 4)

            if d1 < Q:
                coefficients.append(d1)
            if len(coefficients) < N and d2 < Q:
                coefficients.append(d2)

            index += 3

        if len(coefficients) == N:
            return Polynomial(coefficients)

        output_length += 168


class CPUPolynomialEngine:
    name = "cpu"

    def forward(self, polys: List[Polynomial]) -> None:
        for poly_index, poly in enumerate(polys):
            coefficients = [int(value) for value in poly.coeffs]
            k = 1
            length = 128

            while length >= 2:
                start = 0
                while start < N:
                    zeta = STANDARD_ZETAS[k]
                    k += 1
                    for j in range(start, start + length):
                        t = multiply_mod_q(zeta, coefficients[j + length])
                        value = coefficients[j]
                        coefficients[j] = mod_q(value + t)
                        coefficients[j + length] = mod_q(value - t)
                    start += length * 2
                length //= 2

            polys[poly_index] = Polynomial(coefficients)

    def inverse(self, polys: List[Polynomial]) -> None:
        for poly_index, poly in enumerate(polys):
            coefficients = [int(value) for value in poly.coeffs]
            k = 127
            length = 2

            while length <= 128:
                start = 0
                while start < N:
                    zeta = STANDARD_ZETAS[k]
                    k -= 1
                    for j in range(start, start + length):
                        t = coefficients[j]
                        u = coefficients[j + length]
                        coefficients[j] = mod_q(t + u)
                        coefficients[j + length] = multiply_mod_q(zeta, mod_q(u - t))
                    start += length * 2
                length *= 2

            coefficients = [multiply_mod_q(value, INVERSE_NTT_SCALE) for value in coefficients]
            polys[poly_index] = Polynomial(coefficients)

    def pointwise_accumulate(self, lhs: Sequence[Polynomial], rhs: Sequence[Polynomial]) -> Polynomial:
        if len(lhs) != len(rhs):
            raise ValueError("Pointwise accumulation requires equal vector lengths.")

        output = [0] * N

        for base in range(128):
            gamma = POINTWISE_GAMMAS[base]
            accum0 = 0
            accum1 = 0

            for index in range(len(lhs)):
                offset = base * 2
                a0 = lhs[index].coeffs[offset]
                a1 = lhs[index].coeffs[offset + 1]
                b0 = rhs[index].coeffs[offset]
                b1 = rhs[index].coeffs[offset + 1]

                c0 = mod_q(multiply_mod_q(a0, b0) + multiply_mod_q(gamma, multiply_mod_q(a1, b1)))
                c1 = mod_q(multiply_mod_q(a0, b1) + multiply_mod_q(a1, b0))

                accum0 = mod_q(accum0 + c0)
                accum1 = mod_q(accum1 + c1)

            output[base * 2] = accum0
            output[(base * 2) + 1] = accum1

        return Polynomial(output)


@dataclass(frozen=True)
class MLKEMKeyPair:
    encapsulation_key: bytes
    decapsulation_key: bytes


@dataclass(frozen=True)
class MLKEMEncapsulation:
    shared_secret: bytes
    ciphertext: bytes


class MLKEM:
    def __init__(self, parameter_set: str = "mlkem768") -> None:
        if parameter_set not in PARAMETER_SETS:
            raise ValueError(f"Unsupported parameter set {parameter_set}.")
        self.parameters = PARAMETER_SETS[parameter_set]
        self.parameter_set = parameter_set
        self.engine = CPUPolynomialEngine()

    def derive_key_pair(self, seed_d: bytes, seed_z: bytes) -> MLKEMKeyPair:
        self._require_length(seed_d, SYM_BYTES)
        self._require_length(seed_z, SYM_BYTES)

        encapsulation_key, decryption_key_pke = self._kpke_key_gen(seed_d)
        decapsulation_key = decryption_key_pke + encapsulation_key + sha3_256(encapsulation_key) + seed_z
        return MLKEMKeyPair(encapsulation_key, decapsulation_key)

    def encapsulate_deterministic(self, encapsulation_key: bytes, randomness: bytes) -> MLKEMEncapsulation:
        self.validate_encapsulation_key(encapsulation_key)
        self._require_length(randomness, SYM_BYTES)

        kr = sha3_512(randomness + sha3_256(encapsulation_key))
        shared_secret = kr[:SHARED_SECRET_BYTES]
        encryption_randomness = kr[SHARED_SECRET_BYTES:2 * SHARED_SECRET_BYTES]
        ciphertext = self._kpke_encrypt(encapsulation_key, randomness, encryption_randomness)
        return MLKEMEncapsulation(shared_secret, ciphertext)

    def decapsulate(self, ciphertext: bytes, decapsulation_key: bytes) -> bytes:
        self.validate_decapsulation_input(decapsulation_key, ciphertext)
        self._require_length(ciphertext, self.parameters.ciphertext_bytes)
        self._require_length(decapsulation_key, self.parameters.decapsulation_key_bytes)

        dk_pke = decapsulation_key[:self.parameters.secret_key_bytes]
        ek_start = self.parameters.secret_key_bytes
        ek_end = ek_start + self.parameters.public_key_bytes
        embedded_encapsulation_key = decapsulation_key[ek_start:ek_end]
        hash_offset = self.parameters.secret_key_bytes + self.parameters.public_key_bytes
        encapsulation_key_hash = decapsulation_key[hash_offset:hash_offset + SYM_BYTES]
        rejection_key = decapsulation_key[-SYM_BYTES:]

        message_prime = self._kpke_decrypt(ciphertext, dk_pke)
        kr_prime = sha3_512(message_prime + encapsulation_key_hash)
        shared_secret_prime = kr_prime[:SHARED_SECRET_BYTES]
        encryption_randomness_prime = kr_prime[SHARED_SECRET_BYTES:2 * SHARED_SECRET_BYTES]
        ciphertext_prime = self._kpke_encrypt(embedded_encapsulation_key, message_prime, encryption_randomness_prime)

        fallback_key = shake_256(rejection_key + ciphertext, SHARED_SECRET_BYTES)
        return constant_time_select(shared_secret_prime, fallback_key, ciphertext != ciphertext_prime)

    def validate_encapsulation_key(self, encapsulation_key: bytes) -> None:
        self._require_length(encapsulation_key, self.parameters.public_key_bytes)
        encoded_polynomials = encapsulation_key[:self.parameters.poly_vector_bytes]
        values = bit_unpack(encoded_polynomials, POLY_BYTE_ENCODE_BITS, self.parameters.k * N)
        if any(value >= Q for value in values):
            raise ValueError("The encapsulation key failed ML-KEM input validation.")

    def validate_decapsulation_input(self, decapsulation_key: bytes, ciphertext: bytes) -> None:
        self._require_length(ciphertext, self.parameters.ciphertext_bytes)
        self._require_length(decapsulation_key, self.parameters.decapsulation_key_bytes)

        ek_start = self.parameters.secret_key_bytes
        ek_end = ek_start + self.parameters.public_key_bytes
        embedded_encapsulation_key = decapsulation_key[ek_start:ek_end]
        expected_hash = sha3_256(embedded_encapsulation_key)
        stored_hash_offset = self.parameters.secret_key_bytes + self.parameters.public_key_bytes
        stored_hash = decapsulation_key[stored_hash_offset:stored_hash_offset + SYM_BYTES]
        if expected_hash != stored_hash:
            raise ValueError("The decapsulation key or ciphertext failed ML-KEM input validation.")

    def _kpke_key_gen(self, seed: bytes) -> tuple[bytes, bytes]:
        self._require_length(seed, SYM_BYTES)

        hashed = sha3_512(seed + bytes([self.parameters.k]))
        rho = hashed[:SYM_BYTES]
        sigma = hashed[SYM_BYTES:2 * SYM_BYTES]
        matrix = self._generate_matrix(rho, transposed=False)

        nonce = 0
        secret_vector, nonce = self._sample_vector(self.parameters.eta1, sigma, nonce)
        error_vector, nonce = self._sample_vector(self.parameters.eta1, sigma, nonce)
        self.engine.forward(secret_vector)
        self.engine.forward(error_vector)

        public_vector: List[Polynomial] = []
        for row_index, row in enumerate(matrix):
            product = self.engine.pointwise_accumulate(row, secret_vector)
            public_vector.append(product.adding(error_vector[row_index]).reduced())

        encapsulation_key = self._encode_field_vector(public_vector) + rho
        decryption_key = self._encode_field_vector(secret_vector)
        return encapsulation_key, decryption_key

    def _kpke_encrypt(self, encapsulation_key: bytes, message: bytes, randomness: bytes) -> bytes:
        self._require_length(encapsulation_key, self.parameters.public_key_bytes)
        self._require_length(message, SYM_BYTES)
        self._require_length(randomness, SYM_BYTES)

        public_vector_bytes = encapsulation_key[:self.parameters.poly_vector_bytes]
        rho = encapsulation_key[self.parameters.poly_vector_bytes:self.parameters.public_key_bytes]
        public_vector = self._decode_field_vector(public_vector_bytes, self.parameters.k)
        transposed_matrix = self._generate_matrix(rho, transposed=True)
        message_polynomial = message_to_polynomial(message)

        nonce = 0
        y, nonce = self._sample_vector(self.parameters.eta1, randomness, nonce)
        e1, nonce = self._sample_vector(self.parameters.eta2, randomness, nonce)
        e2 = sample_polynomial_cbd(self.parameters.eta2, randomness, nonce)
        self.engine.forward(y)

        u: List[Polynomial] = []
        for row in transposed_matrix:
            u.append(self.engine.pointwise_accumulate(row, y))
        self.engine.inverse(u)

        v = self.engine.pointwise_accumulate(public_vector, y)
        v_list = [v]
        self.engine.inverse(v_list)
        v = v_list[0]

        u = [poly.adding(e1[index]).reduced() for index, poly in enumerate(u)]
        v = v.adding(e2).adding(message_polynomial).reduced()

        return self._encode_compressed_vector(u, self.parameters.du) + self._encode_compressed_polynomial(v, self.parameters.dv)

    def _kpke_decrypt(self, ciphertext: bytes, decryption_key: bytes) -> bytes:
        self._require_length(ciphertext, self.parameters.ciphertext_bytes)
        self._require_length(decryption_key, self.parameters.secret_key_bytes)

        c1 = ciphertext[:self.parameters.compressed_poly_vector_bytes]
        c2 = ciphertext[self.parameters.compressed_poly_vector_bytes:self.parameters.ciphertext_bytes]

        u = self._decode_compressed_vector(c1, self.parameters.du, self.parameters.k)
        v = self._decode_compressed_polynomial(c2, self.parameters.dv)
        secret_vector = self._decode_field_vector(decryption_key, self.parameters.k)

        self.engine.forward(u)
        w = self.engine.pointwise_accumulate(secret_vector, u)
        w_list = [w]
        self.engine.inverse(w_list)
        w = w_list[0]
        return polynomial_to_message(v.subtracting(w).reduced())

    def _generate_matrix(self, seed: bytes, transposed: bool) -> List[List[Polynomial]]:
        return [
            [
                sample_ntt(seed + bytes([row if transposed else column, column if transposed else row]))
                for column in range(self.parameters.k)
            ]
            for row in range(self.parameters.k)
        ]

    def _sample_vector(self, eta: int, seed: bytes, nonce: int) -> tuple[List[Polynomial], int]:
        vector = [sample_polynomial_cbd(eta, seed, nonce + index) for index in range(self.parameters.k)]
        return vector, (nonce + self.parameters.k) & 0xFF

    def _encode_field_vector(self, vector: Sequence[Polynomial]) -> bytes:
        return b"".join(self._encode_field_polynomial(poly) for poly in vector)

    def _decode_field_vector(self, data: bytes, polynomial_count: int) -> List[Polynomial]:
        return [
            self._decode_field_polynomial(data[index * POLY_BYTES:(index + 1) * POLY_BYTES])
            for index in range(polynomial_count)
        ]

    def _encode_field_polynomial(self, polynomial: Polynomial) -> bytes:
        return bit_pack([positive_representative(value) for value in polynomial.coeffs], POLY_BYTE_ENCODE_BITS)

    def _decode_field_polynomial(self, data: bytes) -> Polynomial:
        return Polynomial([mod_q(value) for value in bit_unpack(data, POLY_BYTE_ENCODE_BITS, N)])

    def _encode_compressed_vector(self, vector: Sequence[Polynomial], bits: int) -> bytes:
        return b"".join(self._encode_compressed_polynomial(poly, bits) for poly in vector)

    def _decode_compressed_vector(self, data: bytes, bits: int, polynomial_count: int) -> List[Polynomial]:
        poly_size = N * bits // 8
        return [
            self._decode_compressed_polynomial(data[index * poly_size:(index + 1) * poly_size], bits)
            for index in range(polynomial_count)
        ]

    def _encode_compressed_polynomial(self, polynomial: Polynomial, bits: int) -> bytes:
        return bit_pack([compress_coefficient(value, bits) for value in polynomial.coeffs], bits)

    def _decode_compressed_polynomial(self, data: bytes, bits: int) -> Polynomial:
        return Polynomial([decompress_coefficient(value, bits) for value in bit_unpack(data, bits, N)])

    @staticmethod
    def _require_length(data: bytes, expected: int) -> None:
        if len(data) != expected:
            raise ValueError(f"Invalid byte length. Expected {expected}, received {len(data)}.")


def constant_time_select(primary: bytes, fallback: bytes, use_fallback: bool) -> bytes:
    if len(primary) != len(fallback):
        raise ValueError("Selections must have equal length.")
    mask = 0xFF if use_fallback else 0x00
    return bytes(((primary_byte & (~mask & 0xFF)) | (fallback_byte & mask)) for primary_byte, fallback_byte in zip(primary, fallback))
