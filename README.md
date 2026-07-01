# Rekabetçi Oyun Sohbeti Toksiklik Sınıflandırıcısı

Oyun içi sohbet mesajlarını **non-toxic / moderately-toxic / highly-toxic** olarak sınıflandıran
klasik ML tabanlı bir model (TF-IDF + Logistic Regression / Linear SVM).

## Veri seti

Gerçek rekabetçi oyun sohbeti (Valorant TR dahil) İngilizce oyun argosuyla (gg, ez, noob,
afk, int...) Türkçe küfürü ve nefret söylemini/tehditleri bir arada içerdiği için üç veri seti
birleştirilip tek bir 0/1/2 toksiklik ölçeğine indirgeniyor ([`src/data_loader.py`](src/data_loader.py)):

- [`dffesalbon/dota-2-toxic-chat-data`](https://huggingface.co/datasets/dffesalbon/dota-2-toxic-chat-data) —
  İngilizce, Dota 2 maç sohbeti, 2.552 mesaj, zaten 0=non-toxic/1=moderately/2=highly etiketli.
- [`Overfit-GM/turkish-toxic-language`](https://huggingface.co/datasets/Overfit-GM/turkish-toxic-language) —
  Türkçe, birden fazla toksiklik/nefret söylemi çalışmasının birleşimi, 77.800 mesaj.
  `target` alanı OTHER/PROFANITY/INSULT/RACIST/SEXIST kategorilerinden oluşuyor; bunlar
  şu şekilde eşleniyor: OTHER (is_toxic=0) → non-toxic, PROFANITY/INSULT → moderately-toxic,
  **RACIST/SEXIST (hedefli nefret söylemi) → highly-toxic**.
- [`thesofakillers/jigsaw-toxic-comment-classification-challenge`](https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge) —
  İngilizce, Wikipedia yorumları, 159.571 mesaj (çok-etiketli: toxic/severe_toxic/obscene/
  threat/insult/identity_hate). **threat/identity_hate/severe_toxic (tehdit, hedefli nefret
  söylemi, aşırı toksiklik) → highly-toxic**, toxic/obscene/insult → moderately-toxic. Bu
  veri seti özellikle "kışkırtma"/tehdit tarafını güçlendiriyor — oyun sohbeti veri setlerinde
  bu tarz açık tehditler nadir. Domain farkı (Wikipedia vs oyun sohbeti) ve devasa non-toxic
  çoğunluğu TF-IDF kelime dağarcığını ve sınıf dengesini bozmasın diye, bu veri setinden
  alınan non-toxic satırlar 20.000 ile sınırlandırılıyor; toxic/hate/threat satırların
  tamamı kullanılıyor.

Bu üçünde de ayrı train/val/test split'i olmayanlar için (Türkçe ve Jigsaw)
`data_loader.py` içinde stratified split üretiliyor.

Valorant'ın chat loglarına resmi erişim sağlayan bir API'si olmadığı için bu hazır, etiketli
veri setleri başlangıç noktası olarak seçildi. Gerçek Valorant mesajlarıyla ince ayar
(fine-tune) yapılması doğruluğu daha da artırır.

**Not:** `non-toxic` sınıfı hem nötr hem de işbirlikçi mesajları kapsıyor, ayrı bir
"işbirlikçi" etiketi yok. Bu ayrımı istersen, `non-toxic` tahmin edilen mesajlar üzerinde
ikinci bir aşamada basit bir duygu/pozitiflik skoru eklenebilir.

## Model ve doğruluk

[`src/train.py`](src/train.py), kelime (1-2 gram) ve karakter (3-5 gram, `char_wb`) TF-IDF
özelliklerini birleştirip (karakter n-gram'lar "s1ktir", "a$$" gibi yazımla gizlenmiş küfürleri
yakalıyor), birkaç C değeri için Logistic Regression ve Linear SVM'i dener; validation
macro F1'i en yüksek olan test setinde raporlanıp `models/` altına kaydediliyor.

Güncel test sonucu (linear_svc, C=0.1): **accuracy 0.87, macro F1 0.83**
(non-toxic F1 0.93, moderately-toxic F1 0.84, highly-toxic F1 0.72).

### Filtre kaçırma (obfuscation) önlemleri

[`preprocess.py`](src/preprocess.py) küfürlerin filtreden kaçmak için rakam/sembolle
("s1ktir", "g4vat", "a$$"), Türkçe karaktersiz ("piç"→"pic", "göt"→"got") ya da harfleri
ayırarak ("s.i.k.t.i.r", "a.m.k") yazılmasına karşı üç normalizasyon uyguluyor: rakam/sembol→harf
çevirisi, Türkçe karakter sadeleştirme (her ikisi de orijinal metnin yanına ekleniyor, üzerine
yazılmıyor) ve tek harflerin nokta/tire/alt çizgi/boşlukla ayrıldığı kalıpları birleştirme.

### Bulanık eşleştirme güvenlik ağı (lexicon)

TF-IDF, standalone `oc` gibi 2-3 harflik bağlamsız kısaltmalarda veya `iktir`/`aslak` gibi
eksik/harf-karışık yazımlarda yeterli sinyale sahip değil — bu tarz mesajlar çoğu zaman tek
bir özellik (feature) sunuyor. [`src/lexicon.py`](src/lexicon.py) bunun için küçük, kürastize
edilmiş bir kök-kelime listesi (oc, amk, piç, göt, siktir, salak, aptal, orospu, gavat,
yavşak, şerefsiz, pezevenk, kaltak, ibne) tutup her kelimeyi bu listeyle düzenleme mesafesi
(Levenshtein) ile karşılaştırıyor; kısa kökler için (≤3 harf) sadece tam eşleşme, daha uzunlar
için 1-2 harflik sapmaya izin veriliyor (yanlış pozitifi önlemek için eşik kök uzunluğuna göre
ölçekleniyor). Bu katman ML modelinin tahminini **sadece yükseltiyor, asla düşürmüyor** —
ana sınıflandırma sinyali hâlâ istatistiksel model, lexicon sadece onun kör noktasını kapatan
bir güvenlik ağı. Bu, projeyi salt ML yaklaşımından hibrit (ML + kural) bir yaklaşıma taşıyor;
listenin elle güncel tutulması gerekiyor.

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

```bash
# Modeli eğit (veri setini otomatik indirir, models/ altına vectorizer + model kaydeder)
python src/train.py

# Yeni mesajları sınıflandır (CLI)
python src/predict.py "gg ez noobs" "nice play team, well played"

# Sohbet tarzı test arayüzü (Tkinter, tarayıcı/sunucu gerekmez)
python app.py
```

## Yapı

```
app.py             # Tkinter tabanlı sohbet test arayüzü
src/
  data_loader.py   # İngilizce + Türkçe veri setlerini indirip birleştirir
  preprocess.py    # Metin temizleme (URL, tekrarlayan karakterler, Türkçe karakter/büyük-küçük harf düzeltmeleri, obfuscation normalizasyonu)
  lexicon.py       # Kısa/typo'lu küfürler için bulanık eşleştirme güvenlik ağı
  train.py         # TF-IDF + LogisticRegression/LinearSVC eğitimi ve değerlendirme
  predict.py       # Eğitilmiş modelle (ML + lexicon) tahmin CLI'ı
models/            # Eğitim sonrası oluşur (vectorizer.joblib, classifier.joblib)
```

## Sonraki adımlar (kapsam dışı, ileride eklenebilir)

- Oyun içi performans metrikleriyle (K/D, win-rate) iletişim tarzını korele eden analiz.
- Transformer tabanlı (BERT/DistilBERT) fine-tuning ile doğruluk artırımı.
- Valorant'a özgü gerçek chat verisiyle domain adaptasyonu.
