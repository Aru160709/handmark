"""
=====================================================================
 Gesture-Controlled Camera & Air Canvas
=====================================================================
Aplikasi webcam yang dikendalikan dengan gestur tangan.

Gestur:
  1. DUA TANGAN BENTUK "L"  -> membentuk bingkai foto.
     Tahan stabil ~2 detik -> hitung mundur 3,2,1 -> foto area bingkai
     disimpan otomatis ke folder "foto_hasil".
  2. SATU JARI TELUNJUK     -> menggambar garis cyan di udara.
  3. TELAPAK TERBUKA (5 jari) -> menghapus semua coretan.

Tombol keyboard:
  q -> keluar dari aplikasi

Library: opencv-python, mediapipe, numpy
=====================================================================
"""

import os
import math
import time
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np

# ---------------------------------------------------------------
# PENGATURAN (boleh diubah-ubah)
# ---------------------------------------------------------------
CAMERA_INDEX = 0            # 0 = webcam utama. Coba 1 kalau tidak muncul.
FRAME_WIDTH = 1280          # resolusi yang diminta dari webcam
FRAME_HEIGHT = 720

HOLD_SECONDS = 2.0          # lama bingkai harus ditahan sebelum countdown
COUNTDOWN_SECONDS = 3       # hitung mundur 3, 2, 1
STABLE_TOLERANCE = 40       # toleransi gerak bingkai (piksel) agar dianggap stabil
MIN_BOX_SIZE = 100          # ukuran minimal bingkai (piksel)
LOST_GRACE = 0.7            # detik toleransi bila gestur hilang saat countdown
COOLDOWN_SECONDS = 2.0      # jeda setelah foto agar tidak langsung foto lagi

CLEAR_HOLD_SECONDS = 0.4    # telapak harus terbuka sebentar agar tidak terhapus tak sengaja
BRUSH_COLOR = (255, 255, 0) # warna kuas (BGR) = cyan / biru muda
BRUSH_THICKNESS = 6         # tebal garis
SMOOTHING = 0.6             # 0 - 0.9 ; makin besar makin halus tapi agak lambat

SAVE_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "foto_hasil")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


# ---------------------------------------------------------------
# BAGIAN 1: FUNGSI BANTU DETEKSI JARI
# ---------------------------------------------------------------
def jarak(a, b):
    """Menghitung jarak antara dua titik (x, y)."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def ambil_titik(hand_landmarks, w, h):
    """Mengubah 21 titik tangan MediaPipe (0-1) menjadi koordinat piksel."""
    return [(lm.x * w, lm.y * h) for lm in hand_landmarks.landmark]


def status_jari(pts):
    """
    Mengembalikan daftar 5 nilai True/False:
    [ibu jari, telunjuk, tengah, manis, kelingking]
    True  = jari terentang (lurus)
    False = jari menekuk

    Cara kerja: jari dianggap lurus kalau ujung jarinya LEBIH JAUH dari
    pergelangan tangan dibanding sendi tengahnya. Cara ini tetap bekerja
    walaupun tangan dimiringkan.
    """
    wrist = pts[0]
    ukuran_telapak = jarak(pts[0], pts[9])  # pergelangan -> pangkal jari tengah

    # Ibu jari: ujungnya harus jauh dari pangkal telunjuk dan dari pangkal kelingking
    ibu_jari = (
        jarak(pts[4], pts[5]) > 0.65 * ukuran_telapak
        and jarak(pts[4], pts[17]) > jarak(pts[3], pts[17])
    )

    # Empat jari lain: pasangan (ujung, sendi tengah)
    pasangan = [(8, 6), (12, 10), (16, 14), (20, 18)]
    lainnya = [jarak(pts[tip], wrist) > 1.1 * jarak(pts[pip], wrist) for tip, pip in pasangan]

    return [ibu_jari] + lainnya


def is_gestur_L(jari):
    """Gestur "L": ibu jari + telunjuk terentang, 3 jari lain menekuk."""
    return jari[0] and jari[1] and not jari[2] and not jari[3] and not jari[4]


def is_gestur_telunjuk(jari):
    """Gestur menggambar: HANYA telunjuk yang lurus."""
    return jari[1] and not jari[0] and not jari[2] and not jari[3] and not jari[4]


def is_telapak_terbuka(jari):
    """Gestur hapus: kelima jari terentang."""
    return all(jari)


# ---------------------------------------------------------------
# BAGIAN 2: MESIN PENGAMBIL FOTO (bingkai -> tahan -> countdown -> foto)
# ---------------------------------------------------------------
class PengambilFoto:
    """
    Mengatur alur: IDLE -> HOLDING (tahan bingkai) -> COUNTDOWN -> ambil foto.
    """

    def __init__(self):
        self.state = "idle"
        self.ref_box = None        # bingkai acuan untuk cek kestabilan
        self.t_mulai = 0.0         # waktu mulai tahap saat ini
        self.box_terkunci = None   # bingkai yang dipakai untuk memotret
        self.terakhir_terlihat = 0.0
        self.cooldown_sampai = 0.0

    def reset(self):
        """Kembali ke keadaan awal."""
        self.state = "idle"
        self.ref_box = None
        self.box_terkunci = None

    @staticmethod
    def _stabil(box_a, box_b):
        """True bila keempat sisi bingkai hampir tidak bergeser."""
        return all(abs(a - b) <= STABLE_TOLERANCE for a, b in zip(box_a, box_b))

    def update(self, box, now):
        """
        box: (x1, y1, x2, y2) atau None bila bingkai tidak terdeteksi.
        Mengembalikan bingkai (x1,y1,x2,y2) saat HARUS memotret, selain itu None.
        """
        if now < self.cooldown_sampai:
            return None

        if self.state == "idle":
            if box is not None:
                self.ref_box = box
                self.t_mulai = now
                self.state = "holding"

        elif self.state == "holding":
            if box is None:
                self.reset()
            elif self._stabil(box, self.ref_box):
                if now - self.t_mulai >= HOLD_SECONDS:
                    self.state = "countdown"
                    self.t_mulai = now
                    self.box_terkunci = box
                    self.terakhir_terlihat = now
            else:  # bingkai bergeser -> mulai hitung ulang
                self.ref_box = box
                self.t_mulai = now

        elif self.state == "countdown":
            if box is not None:
                self.box_terkunci = box  # bingkai tetap mengikuti tangan
                self.terakhir_terlihat = now
            elif now - self.terakhir_terlihat > LOST_GRACE:
                self.reset()  # gestur hilang terlalu lama -> batal
                return None

            if now - self.t_mulai >= COUNTDOWN_SECONDS:
                hasil = self.box_terkunci
                self.reset()
                self.cooldown_sampai = now + COOLDOWN_SECONDS
                return hasil

        return None

    def progres_tahan(self, now):
        """Nilai 0.0 - 1.0 untuk progress bar saat menahan bingkai."""
        if self.state != "holding":
            return 0.0
        return min(1.0, (now - self.t_mulai) / HOLD_SECONDS)

    def angka_countdown(self, now):
        """Angka 3, 2, 1 yang tampil di layar (None bila tidak countdown)."""
        if self.state != "countdown":
            return None
        sisa = COUNTDOWN_SECONDS - int(now - self.t_mulai)
        return max(1, min(COUNTDOWN_SECONDS, sisa))


# ---------------------------------------------------------------
# BAGIAN 3: FUNGSI TAMPILAN (overlay teks, bingkai, flash)
# ---------------------------------------------------------------
def tulis_teks(img, teks, pos, skala=0.8, warna=(255, 255, 255), tebal=2):
    """Menulis teks dengan bayangan hitam supaya mudah dibaca."""
    cv2.putText(img, teks, pos, cv2.FONT_HERSHEY_SIMPLEX, skala, (0, 0, 0), tebal + 3, cv2.LINE_AA)
    cv2.putText(img, teks, pos, cv2.FONT_HERSHEY_SIMPLEX, skala, warna, tebal, cv2.LINE_AA)


def teks_tengah(img, teks, skala, warna, tebal):
    """Menulis teks besar tepat di tengah layar (untuk angka countdown)."""
    h, w = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, skala, tebal)
    tulis_teks(img, teks, ((w - tw) // 2, (h + th) // 2), skala, warna, tebal)


def gambar_bingkai(img, box, titik_jari):
    """Menggambar kotak bingkai + titik di keempat ujung jari."""
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
    for p in titik_jari:
        cv2.circle(img, (int(p[0]), int(p[1])), 9, (0, 255, 255), -1)
        cv2.circle(img, (int(p[0]), int(p[1])), 9, (0, 0, 0), 2)


def efek_flash(img, alpha):
    """Menimpa layar dengan warna putih transparan (efek blitz kamera)."""
    putih = np.full_like(img, 255)
    return cv2.addWeighted(putih, alpha, img, 1 - alpha, 0)


def simpan_foto(foto_bersih, box):
    """
    Memotong gambar sesuai bingkai lalu menyimpannya sebagai .jpg
    dengan nama berisi timestamp. Mengembalikan path file (atau None).
    """
    h, w = foto_bersih.shape[:2]
    x1, y1, x2, y2 = box
    x1, x2 = max(0, x1), min(w, x2)   # pastikan tidak keluar layar
    y1, y2 = max(0, y1), min(h, y2)
    if x2 - x1 < 10 or y2 - y1 < 10:
        return None

    os.makedirs(SAVE_FOLDER, exist_ok=True)
    nama = datetime.now().strftime("foto_%Y%m%d_%H%M%S.jpg")
    path = os.path.join(SAVE_FOLDER, nama)
    cv2.imwrite(path, foto_bersih[y1:y2, x1:x2])
    return path


# ---------------------------------------------------------------
# BAGIAN 4: PROGRAM UTAMA
# ---------------------------------------------------------------
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    if not cap.isOpened():
        print("Webcam tidak bisa dibuka. Coba ubah CAMERA_INDEX di bagian atas kode.")
        return

    canvas = None                 # layer kanvas gambar (terpisah dari kamera)
    titik_sebelumnya = None       # posisi ujung telunjuk sebelumnya (untuk menyambung garis)
    mulai_telapak = None          # waktu telapak mulai terbuka
    pesan, pesan_sampai = "", 0.0 # pesan singkat di layar
    flash_mulai = -10.0           # waktu flash terakhir
    foto = PengambilFoto()

    # Mendeteksi maksimal 2 tangan
    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    ) as hands:

        while True:
            ok, frame = cap.read()
            if not ok:
                print("Gagal membaca frame dari webcam.")
                break

            frame = cv2.flip(frame, 1)  # mirror agar seperti bercermin
            h, w = frame.shape[:2]
            now = time.time()

            # Buat kanvas baru bila belum ada / ukuran berubah
            if canvas is None or canvas.shape[:2] != (h, w):
                canvas = np.zeros((h, w, 3), dtype=np.uint8)

            # --- Deteksi tangan (MediaPipe butuh format RGB) ---
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hasil = hands.process(rgb)

            daftar_tangan = []  # tiap item: (landmarks, titik_piksel, status_jari)
            if hasil.multi_hand_landmarks:
                for lm in hasil.multi_hand_landmarks:
                    pts = ambil_titik(lm, w, h)
                    daftar_tangan.append((lm, pts, status_jari(pts)))

            # --- Gabungkan kanvas coretan ke frame kamera ---
            tampilan = frame.copy()
            mask = canvas.any(axis=2)          # piksel yang ada coretannya
            tampilan[mask] = canvas[mask]
            foto_bersih = tampilan.copy()      # salinan tanpa bingkai/teks untuk disimpan

            # --- Gestur 1: dua tangan "L" membentuk bingkai ---
            tangan_L = [t for t in daftar_tangan if is_gestur_L(t[2])]
            box, titik_jari = None, []
            if len(tangan_L) == 2:
                titik_jari = [t[1][4] for t in tangan_L] + [t[1][8] for t in tangan_L]
                xs = [p[0] for p in titik_jari]
                ys = [p[1] for p in titik_jari]
                kotak = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
                if (kotak[2] - kotak[0] >= MIN_BOX_SIZE) and (kotak[3] - kotak[1] >= MIN_BOX_SIZE):
                    box = kotak

            mode_bingkai = box is not None

            # Update mesin foto; jika waktunya memotret -> simpan
            kotak_foto = foto.update(box, now)
            if kotak_foto is not None:
                path = simpan_foto(foto_bersih, kotak_foto)
                flash_mulai = now
                pesan = f"Foto tersimpan: {os.path.basename(path)}" if path else "Foto gagal disimpan"
                pesan_sampai = now + 3.0
                if path:
                    print("Foto tersimpan di:", path)

            # --- Gestur 2: telunjuk -> menggambar (tidak aktif saat mode bingkai) ---
            sedang_menggambar = False
            if not mode_bingkai:
                for lm, pts, jari in daftar_tangan:
                    if is_gestur_telunjuk(jari):
                        x, y = pts[8]  # ujung telunjuk = kuas
                        if titik_sebelumnya is None:
                            halus = (x, y)
                        else:  # haluskan gerakan supaya garis tidak bergerigi
                            halus = (
                                SMOOTHING * titik_sebelumnya[0] + (1 - SMOOTHING) * x,
                                SMOOTHING * titik_sebelumnya[1] + (1 - SMOOTHING) * y,
                            )
                        if titik_sebelumnya is not None:
                            cv2.line(
                                canvas,
                                (int(titik_sebelumnya[0]), int(titik_sebelumnya[1])),
                                (int(halus[0]), int(halus[1])),
                                BRUSH_COLOR, BRUSH_THICKNESS, cv2.LINE_AA,
                            )
                        titik_sebelumnya = halus
                        cv2.circle(tampilan, (int(halus[0]), int(halus[1])), 10, BRUSH_COLOR, -1)
                        sedang_menggambar = True
                        break
            if not sedang_menggambar:
                titik_sebelumnya = None  # angkat "kuas" -> garis tidak tersambung

            # --- Gestur 3: telapak terbuka -> hapus kanvas ---
            ada_telapak = any(is_telapak_terbuka(t[2]) for t in daftar_tangan)
            if ada_telapak:
                if mulai_telapak is None:
                    mulai_telapak = now
                elif now - mulai_telapak >= CLEAR_HOLD_SECONDS and canvas.any():
                    canvas[:] = 0
                    pesan, pesan_sampai = "Kanvas dihapus", now + 1.5
            else:
                mulai_telapak = None

            # --- Gambar kerangka tangan (agar terlihat terdeteksi) ---
            for lm, pts, jari in daftar_tangan:
                mp_draw.draw_landmarks(tampilan, lm, mp_hands.HAND_CONNECTIONS)

            # --- Gambar bingkai, progress, countdown ---
            if box is not None:
                gambar_bingkai(tampilan, box, titik_jari)
            elif foto.state == "countdown" and foto.box_terkunci is not None:
                gambar_bingkai(tampilan, foto.box_terkunci, [])

            if foto.state == "holding":
                p = foto.progres_tahan(now)
                cv2.rectangle(tampilan, (20, h - 50), (20 + int(300 * p), h - 30), (0, 255, 0), -1)
                cv2.rectangle(tampilan, (20, h - 50), (320, h - 30), (255, 255, 255), 2)
                tulis_teks(tampilan, "Tahan bingkai...", (20, h - 60), 0.7)

            angka = foto.angka_countdown(now)
            if angka is not None:
                teks_tengah(tampilan, str(angka), 8, (0, 255, 255), 14)

            # --- Efek flash singkat (0.35 detik) ---
            umur_flash = now - flash_mulai
            if 0 <= umur_flash < 0.35:
                tampilan = efek_flash(tampilan, 1.0 - umur_flash / 0.35)

            # --- Teks status ---
            if mode_bingkai or foto.state != "idle":
                status = "Mode: FOTO (bingkai)"
            elif sedang_menggambar:
                status = "Mode: MENGGAMBAR"
            elif ada_telapak:
                status = "Mode: HAPUS (tahan telapak)"
            else:
                status = "Mode: siap"
            tulis_teks(tampilan, status, (20, 35), 0.8, (0, 255, 0))
            tulis_teks(tampilan, "q = keluar", (w - 150, 35), 0.7)
            if now < pesan_sampai:
                tulis_teks(tampilan, pesan, (20, 75), 0.8, (0, 255, 255))

            cv2.imshow("Gesture Camera & Air Canvas", tampilan)

            # Tombol 'q' untuk keluar dengan aman
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
