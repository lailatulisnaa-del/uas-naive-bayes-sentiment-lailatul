# Klasifikasi Sentimen Menggunakan Naive Bayes

Project ini dibuat untuk memenuhi tugas Ujian Akhir Semester (UAS)
pada mata kuliah Natural Language Processing. Sistem yang dibangun
bertujuan untuk mengklasifikasikan teks komentar pengguna ke dalam
kategori sentimen positif, netral, dan negatif secara otomatis.

## Identitas Mahasiswa
Nama : Lailatul Isna  
NIM  : 24146073  

## Deskripsi Sistem
Sistem klasifikasi sentimen ini menggunakan algoritma
Multinomial Naive Bayes sebagai metode utama dalam proses
klasifikasi. Data teks terlebih dahulu melalui tahap preprocessing,
kemudian direpresentasikan dalam bentuk numerik menggunakan metode
TF-IDF sebelum dilakukan proses pelatihan dan evaluasi model.

## Alur Sistem
1. Preprocessing teks (case folding, tokenizing, stopword removal, dan stemming)
2. TF-IDF vectorization
3. Pembagian data menjadi 80% data training dan 20% data testing
4. Training model menggunakan algoritma Multinomial Naive Bayes
5. Evaluasi model menggunakan classification report dan confusion matrix

## Cara Menjalankan Program
1. Pastikan seluruh library yang dibutuhkan telah terpasang dengan menjalankan:
pip install -r requirements.txt


2. Jalankan file utama program:
python main.py


## Output
Program akan menampilkan hasil evaluasi model berupa nilai accuracy,
precision, recall, F1-score, serta confusion matrix sebagai
indikator performa sistem klasifikasi sentimen.
