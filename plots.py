import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import cowaver
import pathlib
from cowaver.modules.reading import (
    SpeechAutoEncoder,
    PhonologicalAwareness,
    PhonologicalRoute
)
from cowaver.utils import (
    evaluar_red,
    descomprimir_archivo,
    listar_clases,
    separar_clases
)
from cowaver.checkpoints import cargar_checkpoint
from cowaver.plots import graficar_train_history, graficar_test_results
from cowaver.datamodules import TinyPairedMel

# Tamaño del dataset disponible
DATASET_SIZE = 928

# Tamaño del bottelenck del autoencoder
H_DIM = 128

# Número de filtros en el autoencoder
N_FILTERS = 16

# Fraccion de palabras a generalizar
FRACTION = 0.25

# Estructura de datos donde guardamos los resultados
CROSS_LANGUAGE_RESULTS = {}

def eval_language(language: str):
    print(f"Evaluando {language}...")

    language_results = {}

    # Rutas a los datos
    workspace_path = pathlib.Path(language.lower())
    zipped_phones_path = workspace_path / f"kalulu-phones-{DATASET_SIZE}.tar.xz"
    zipped_spoken_path = workspace_path / f"kalulu-spoken-{DATASET_SIZE}.tar.xz"

    print(f"Buscando {zipped_phones_path}", end="... ")
    print("OK" if zipped_phones_path.exists() else "ERROR")

    print(f"Buscando {zipped_spoken_path}", end="... ")
    print("OK" if zipped_spoken_path.exists() else "ERROR")

    # Carpeta donde se descomprimirán los datos
    data_path = workspace_path / "data"

    # Carpeta donde se cargan los checkpoints
    checkpoints_path = workspace_path / "checkpoints" / str(DATASET_SIZE)

    # Descomprimimos los datos
    phones_path = descomprimir_archivo(zipped_phones_path, data_path)
    spoken_path = descomprimir_archivo(zipped_spoken_path, data_path)

    palabras = listar_clases(phones_path / "train")
    print("Total de palabras:", len(palabras))

    palabras_a_entrenar, palabras_a_generalizar = separar_clases(
        clases=palabras,
        fraccion=FRACTION
    )
    print("Palabras a entrenar:", len(palabras_a_entrenar))
    print("Palabras a generalizar:", len(palabras_a_generalizar))

    # Modulos de datos
    full_data = TinyPairedMel(
        phones_path,
        spoken_path,
        mel_bins=80,
        classes=palabras
    )
    training_data = TinyPairedMel(
        phones_path,
        spoken_path,
        mel_bins=80,
        classes=palabras_a_entrenar
    )
    generalization_data = TinyPairedMel(
        phones_path,
        spoken_path,
        mel_bins=80,
        classes=palabras_a_generalizar
    )

    print("Evaluando Speech AutoEncoder", end="... ") 
    speech_autoencoder = SpeechAutoEncoder(
        h_dim=H_DIM,
        n_filters=N_FILTERS
    )
    cargar_checkpoint(
        net=speech_autoencoder,
        folder=checkpoints_path,
        silent=True
    )
    language_results["speech_autoencoder"] = evaluar_red(
        net=speech_autoencoder,
        data=full_data
    )
    print("OK")

    print("Evaluando Phonological Awareness", end="... ")
    phonological_awareness = PhonologicalAwareness(
        h_dim=H_DIM,
        n_filters=N_FILTERS
    )
    cargar_checkpoint(
        net=phonological_awareness,
        folder=checkpoints_path,
        silent=True
    )
    language_results["phonological_awareness_training"] = evaluar_red(
        net=phonological_awareness,
        data=training_data
    )
    language_results["phonological_awareness_generalization"] = evaluar_red(
        net=phonological_awareness,
        data=generalization_data
    )
    print("OK")

    print("Evaluando Phonological Route", end="... ")
    phonological_route = PhonologicalRoute(
        h_dim=H_DIM,
        n_filters=N_FILTERS
    )
    cargar_checkpoint(
        net=phonological_route,
        folder=checkpoints_path,
        silent=True
    )
    language_results["phonological_route_training"] = evaluar_red(
        net=phonological_route,
        data=training_data
    )
    language_results["phonological_route_generalization"] = evaluar_red(
        net=phonological_route,
        data=generalization_data
    )
    print("OK")

    CROSS_LANGUAGE_RESULTS[language.lower()] = language_results

def plot_accuracies(label: str, sets: list, languages: list):
    language = []
    top = []
    accuracy = []
    word_set = []
    for lang in languages:
        language_results = CROSS_LANGUAGE_RESULTS[lang.lower()]
        for word_s in sets:
            if label == "speech_autoencoder":
                word_set_suffix = ""
            else:
                if "Train" in word_s:
                    word_set_suffix = "_training"
                else:
                    word_set_suffix = "_generalization"
            word_set.extend([word_s, word_s, word_s])
            language.extend([lang, lang, lang])
            top.extend(["Top-1", "Top-3", "Top-5"])
            accuracy.append(
                language_results[f"{label}{word_set_suffix}"].top1 * 100
            )
            accuracy.append(
                language_results[f"{label}{word_set_suffix}"].top3 * 100
            )
            accuracy.append(
                language_results[f"{label}{word_set_suffix}"].top5 * 100
            )
    
    df = pd.DataFrame(
        {
            "Language": language,
            "Top-k": top,
            "Accuracy (%)": accuracy,
            "Set": word_set
        }
    )

    sns.set_context("poster")
    g = sns.catplot(
        data=df, 
        kind="bar", 
        x="Language",
        y="Accuracy (%)", 
        hue="Top-k", 
        palette="Reds_r", 
        col="Set",
        alpha=.6, 
        height=6
    )
    g.set_axis_labels("Language", "Accuracy (%)")
    return g

languages = ["Spanish", "French", "English"]
for language in languages:
    eval_language(language)

full_set = f"Full ({int(DATASET_SIZE)} words)"
training_set = f"Train ({int(DATASET_SIZE * (1 - FRACTION))} words)"
generalization_set = f"Holdout ({int(DATASET_SIZE * FRACTION)} words)"

g = plot_accuracies("speech_autoencoder", [full_set], languages)
g.savefig(
    "plots/speech_autoencoder.svg",
    format="svg",
    transparent=True,
    bbox_inches="tight"
)

g = plot_accuracies(
    label="phonological_awareness",
    sets=[training_set, generalization_set],
    languages=languages
)
g.savefig(
    "plots/phonological_awareness.svg",
    format="svg",
    transparent=True,
    bbox_inches="tight"
)

g = plot_accuracies(
    label="phonological_route",
    sets=[training_set, generalization_set],
    languages=languages
)
g.savefig(
    "plots/phonological_route.svg",
    format="svg",
    transparent=True,
    bbox_inches="tight"
)
