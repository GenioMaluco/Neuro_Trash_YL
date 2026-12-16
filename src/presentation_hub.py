"""
Módulo de Presentación Final, Tour Guiado y Biblioteca de Entregables para Neuro_Trash_YL.
Integra el modal de bienvenida inicial (Tour Guiado vs. Explorar), la guía tutorial,
los objetivos del proyecto, los resultados completos y el visor/descarga del Artículo IEEE
y todos los Productos Metacognitivos del Grupo 3 (ULACIT).
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Callable, Dict, List

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_DIR / "docs"
ENTREGABLES_DIR = DOCS_DIR / "entregables"
ASSETS_DIR = DOCS_DIR / "assets"

DELIVERABLES_CATALOG: List[Dict[str, str]] = [
    {
        "id": "ieee-pdf",
        "title": "Artículo Científico IEEE — Neuro Trash (Trabajo Completo)",
        "category": "Artículo Científico IEEE",
        "tag": "Artículo IEEE",
        "file": "Neuro_Trash_IEEE.pdf",
        "mime": "application/pdf",
        "desc": "Documento científico final en formato IEEEtran: arquitectura AIoT en 4 capas, formulación matemática, Test Sets A/B/C y resultados.",
    },
    {
        "id": "ent-7",
        "title": "Entregable 7 — Gemelo Digital AR Neón y HITL",
        "category": "Productos Metacognitivos",
        "tag": "Metacognitivo #7",
        "file": "Entregable7_Gemelo_Digital.pdf",
        "mime": "application/pdf",
        "desc": "Póster oficial ULACIT del Gemelo Digital: siluetas AR neón, lienzo clicable HITL P1..Pn, espejo GPIO 18 y reentrenamiento web.",
    },
    {
        "id": "poster-g3",
        "title": "PosterPaper Oficial — Entregable 5 (Grupo 3)",
        "category": "Póster y Exposición",
        "tag": "Póster Oficial",
        "file": "PosterPaper_Entregable5_Grupo3.pdf",
        "mime": "application/pdf",
        "desc": "Póster científico de exposición de Grupo 3 con problema, arquitectura, resultados y viabilidad de Neuro Trash.",
    },
    {
        "id": "ent-1",
        "title": "Entregable 1 — Idea del Proyecto y Problemática",
        "category": "Productos Metacognitivos",
        "tag": "Metacognitivo #1",
        "file": "Entregable1_Idea_del_Proyecto.pdf",
        "mime": "application/pdf",
        "desc": "Planteamiento del problema de residuos sólidos, justificación ambiental y propuesta de estación inteligente AIoT.",
    },
    {
        "id": "ent-2",
        "title": "Entregable 2 — Arquitectura de Solución IoT",
        "category": "Productos Metacognitivos",
        "tag": "Metacognitivo #2",
        "file": "Entregable2_Arquitectura.pdf",
        "mime": "application/pdf",
        "desc": "Diseño por capas (Percepción, Edge/Fog, Red MQTT, Actuación y Nube) y selección de componentes electrónicos.",
    },
    {
        "id": "ent-3",
        "title": "Entregable 3 — Selección del Modelo de IA",
        "category": "Productos Metacognitivos",
        "tag": "Metacognitivo #3",
        "file": "Entregable3_Seleccion_del_Modelo.pdf",
        "mime": "application/pdf",
        "desc": "Comparativa de arquitecturas de visión computacional (MobileNetV3, k-NN, YOLOv8) para inferencia en el borde.",
    },
    {
        "id": "ent-4",
        "title": "Entregable 4 — Pipeline de Datos y Dataset",
        "category": "Productos Metacognitivos",
        "tag": "Metacognitivo #4",
        "file": "Entregable4_Pipeline_de_Datos.pdf",
        "mime": "application/pdf",
        "desc": "Ingesta, curación, aumento de datos, división train/val (80/20) y telemetría estructurada.",
    },
    {
        "id": "ent-5",
        "title": "Entregable 5 — Caso Aplicado (ULACIT y Municipalidades)",
        "category": "Productos Metacognitivos",
        "tag": "Metacognitivo #5",
        "file": "Entregable5_Caso_Aplicado.pdf",
        "mime": "application/pdf",
        "desc": "Escenario operativo real, alertas al 80% de llenado para rutas de recolección y análisis de viabilidad.",
    },
    {
        "id": "ent-13",
        "title": "Entregable 13 — Seguridad, Privacidad y Confianza AIoT",
        "category": "Productos Metacognitivos",
        "tag": "Metacognitivo #13",
        "file": "Entregable13_Seguridad_y_Confianza.pdf",
        "mime": "application/pdf",
        "desc": "Análisis de amenazas en nodos Edge/MQTT, privacidad óptica (filtrado de personas) y gobernanza.",
    },
    {
        "id": "guion-expo",
        "title": "Guión de Exposición Final — Proyecto IoT Grupo 3",
        "category": "Póster y Exposición",
        "tag": "Exposición",
        "file": "Guion_Exposicion_Proyecto_IoT_Grupo3.pdf",
        "mime": "application/pdf",
        "desc": "Estructura narrativa y distribución de tiempos del equipo para la defensa técnica del proyecto.",
    },
    {
        "id": "ieee-tex",
        "title": "Código Fuente LaTeX del Artículo IEEE",
        "category": "Artículo Científico IEEE",
        "tag": "Fuente LaTeX",
        "file": "Neuro_Trash_IEEE.tex",
        "mime": "text/plain",
        "desc": "Archivo fuente LaTeX (IEEEtran) compilable en Overleaf con ecuaciones, tablas y referencias.",
    },
    {
        "id": "bench-json",
        "title": "Resultados Completos del Benchmark (JSON)",
        "category": "Datos y Benchmarks",
        "tag": "Dataset JSON",
        "file": "resultados_benchmark.json",
        "mime": "application/json",
        "desc": "Métricas reproducibles exactas de Test Set A (537 imágenes) y Test Set B (180 muestras estratificadas).",
    },
    {
        "id": "bench-csv",
        "title": "Tabla de Latencias E2E por Imagen (CSV)",
        "category": "Datos y Benchmarks",
        "tag": "Datos CSV",
        "file": "resultados_test_set_b.csv",
        "mime": "text/csv",
        "desc": "Registro por imagen de tiempos de detección, silueta, clasificación y cumplimiento del SLA de 180 ms.",
    },
]

TOUR_STEPS = [
    (
        "1. Objetivos y Problemática que Resuelve",
        "Neuro Trash automatiza la segregación de residuos sólidos en campus universitarios y municipalidades "
        "usando una **Raspberry Pi 4/5** en el borde (en lugar de sistemas NIR industriales costosos), "
        "garantizando decisiones locales bajo **180 ms** y evitando la contaminación cruzada mediante una "
        "compuerta de incertidumbre (**0° Standby → Human-in-the-Loop**).",
    ),
    (
        "2. Guía Tutorial: Cómo Funciona en 4 Capas",
        "1) **Captura Óptica** (USB/CSI, teléfono vía VDO.Ninja o fotos web) + ultrasónico `HC-SR04`.\n"
        "2) **Inferencia Híbrida YOLOv8** (`YOLOv8n` / `YOLOv8s-World` + silueta `GrabCut/Canny` + `YOLOv8n-cls`).\n"
        "3) **Gemelo Digital y Raspberry Pi (`GPIO 18`)**: envía el ángulo PWM exacto (`30°–175°`) al ServoMotor y publica JSON por MQTT.\n"
        "4) **Human-in-the-Loop (HITL)**: los objetos inciertos caen a revisión humana para etiquetado y fine-tune de `best.pt`.",
    ),
    (
        "3. Artículo Científico IEEE y Productos Metacognitivos",
        "En la pestaña **📚 Artículo IEEE y Entregables** de esta presentación tienes listados los **13 archivos oficiales** "
        "de Grupo 3: el **Artículo Científico IEEE**, los **7 Productos Metacognitivos** (Entregables 1, 2, 3, 4, 5, 7 y 13), "
        "el **Póster Oficial**, el **Guión de Exposición** y los archivos de benchmark, listos para previsualizar en línea o descargar.",
    ),
    (
        "4. Resultados Verificados del Trabajo Completo",
        "Sobre 537 imágenes de validación (`Test Set A`), `YOLOv8n-cls` obtuvo **92.74% Top-1**, **100% Top-5** y **91.07% Macro-F1** "
        "en **4.86 ms**. En pruebas extremo a extremo (`Test Set B`), alcanzó **58.43 ms** (`fast_hybrid`) y **94.51 ms** (`world_hybrid`), "
        "cumpliendo en el **100% de los eventos** el SLA en tiempo real (< 180 ms).",
    ),
    (
        "5. Explora las Herramientas Interactivas",
        "Usa la barra lateral izquierda para navegar entre:\n"
        "- **🏭 Simulación Banda + Servo RPi + HITL:** observa la banda transportadora, señal PWM, ServoMotor y reentrenamiento HITL en vivo.\n"
        "- **🖼️ Laboratorio e entrenamiento HITL:** evalúa imágenes reales con YOLO, dibuja contornos `P1..Pn` y reentrena `best.pt`.\n"
        "- **📷 Cámara / 📱 Teléfono:** conecta tu cámara real o celular para inferencia en tiempo real.",
    ),
]


def _render_pdf_preview(pdf_path: Path, height: int = 620) -> None:
    data = pdf_path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    html = (
        f'<iframe src="data:application/pdf;base64,{b64}" '
        f'width="100%" height="{height}" style="border:1px solid rgba(0,245,255,0.35); border-radius:10px;"></iframe>'
    )
    st.markdown(html, unsafe_allow_html=True)


@st.dialog("♻️ Bienvenido a Neuro Trash — Presentación y Tour Guiado", width="large")
def show_welcome_tour_dialog(go_to_mode: Callable[[str], None], sim_mode: str) -> None:
    """Modal inicial que pregunta si el usuario desea hacer el Tour Guiado o explorar libremente."""
    tour_active = st.session_state.get("tour_active", False)
    tour_step = int(st.session_state.get("tour_step", 0))

    if not tour_active:
        st.markdown(
            "### Estación Autónoma AIoT de Segregación de Residuos (ULACIT · Grupo 3)\n"
            "Esta plataforma integra la **documentación científica completa (Artículo IEEE y 7 Productos Metacognitivos)**, "
            "una **guía tutorial paso a paso**, la **simulación interactiva de banda transportadora + ServoMotor en Raspberry Pi** "
            "y el **motor real YOLOv8 + Laboratorio Human-in-the-Loop (HITL)**."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Top-1 Accuracy", "92.74%")
        c2.metric("Latencia E2E", "58.4 ms")
        c3.metric("SLA < 180 ms", "100%")
        c4.metric("Entregables", "13 archivos")

        st.info(
            "**¿Cómo deseas comenzar?** Puedes hacer un **Tour Guiado de 5 pasos** para conocer los objetivos, "
            "cómo funciona el sistema y dónde ver cada archivo, o cerrarlo y empezar a explorar la herramienta de inmediato."
        )

        col_close, col_tour = st.columns(2)
        with col_close:
            if st.button("✕ Cerrar y Explorar la Herramienta", width="stretch"):
                st.session_state.welcome_dismissed = True
                st.session_state.tour_active = False
                st.rerun()
        with col_tour:
            if st.button("🧭 Iniciar Tour Guiado (5 pasos)", type="primary", width="stretch"):
                st.session_state.tour_active = True
                st.session_state.tour_step = 0
                st.rerun()
    else:
        total = len(TOUR_STEPS)
        tour_step = max(0, min(total - 1, tour_step))
        title, body = TOUR_STEPS[tour_step]

        st.progress((tour_step + 1) / total, text=f"Tour Guiado · Paso {tour_step + 1} de {total}")
        st.markdown(f"### {title}")
        st.markdown(body)
        st.divider()

        b1, b2, b3 = st.columns([1, 1, 1.3])
        with b1:
            if st.button("← Anterior", disabled=tour_step == 0, width="stretch"):
                st.session_state.tour_step = tour_step - 1
                st.rerun()
        with b2:
            if st.button("✕ Cerrar Tour", width="stretch"):
                st.session_state.welcome_dismissed = True
                st.session_state.tour_active = False
                st.rerun()
        with b3:
            if tour_step < total - 1:
                if st.button("Siguiente →", type="primary", width="stretch"):
                    st.session_state.tour_step = tour_step + 1
                    st.rerun()
            else:
                if st.button("🏭 Finalizar e Ir a la Simulación", type="primary", width="stretch"):
                    st.session_state.welcome_dismissed = True
                    st.session_state.tour_active = False
                    go_to_mode(sim_mode)
                    st.rerun()


def render_presentation_hub(
    go_to_mode: Callable[[str], None],
    sim_mode: str,
    hitl_mode: str,
) -> None:
    """Vista completa de Presentación, Entregables, Tutorial y Resultados dentro de Streamlit."""
    st.markdown("## 🎓 Neuro_Trash_YL — Web de Presentación Final, Entregables y Tutorial")
    st.caption(
        "ULACIT · Curso 16-0700 / 87-0051 · Grupo 3 (Adrián Araya, José Julián Castro, Alberto Chaves y Antony Solís)"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Exactitud Clasificador", "92.74%", "100% Top-5 · 537 val")
    k2.metric("Latencia Edge E2E", "58.4 ms", "fast_hybrid (94.5 ms world)")
    k3.metric("Cumplimiento SLA", "100%", "Meta < 180 ms")
    k4.metric("Entregables Oficiales", str(len(DELIVERABLES_CATALOG)), "IEEE + 7 Metacognitivos")

    qa1, qa2, qa3 = st.columns(3)
    with qa1:
        if st.button("🏭 Abrir Simulación Banda + Servo + HITL", type="primary", width="stretch"):
            go_to_mode(sim_mode)
            st.rerun()
    with qa2:
        if st.button("🖼️ Ir al Laboratorio YOLO + HITL", width="stretch"):
            go_to_mode(hitl_mode)
            st.rerun()
    with qa3:
        if st.button("🧭 Abrir / Repetir Tour Guiado", width="stretch"):
            st.session_state.welcome_dismissed = False
            st.session_state.tour_active = True
            st.session_state.tour_step = 0
            st.rerun()

    tab_guide, tab_docs, tab_results = st.tabs(
        [
            "🎯 Objetivos y Guía Tutorial",
            "📚 Artículo IEEE y Productos Metacognitivos (13)",
            "📊 Resultados Completos y Figuras IEEE",
        ]
    )

    with tab_guide:
        st.markdown("### 🎯 Problemática y Objetivos que Resuelve Neuro Trash")
        o1, o2 = st.columns(2)
        with o1:
            with st.container(border=True):
                st.markdown("#### 1. Segregación Autónoma a Bajo Costo")
                st.write(
                    "Reemplaza la separación manual (lenta y con riesgos sanitarios) y evita la barrera de inversión "
                    "de espectrómetros NIR industriales empleando una **Raspberry Pi 4/5** con cámara estándar."
                )
            with st.container(border=True):
                st.markdown("#### 3. Cero Contaminación Cruzada (HITL)")
                st.write(
                    "Si la confianza combinada cae bajo el umbral, el servomotor se mantiene en **0° (Standby)** "
                    "y el residuo se envía a **Human-in-the-Loop** para revisión humana y reentrenamiento continuo."
                )
        with o2:
            with st.container(border=True):
                st.markdown("#### 2. Inferencia en el Borde en Tiempo Real (< 180 ms)")
                st.write(
                    "Ejecuta localmente detección, silueta AR y clasificación sin depender de conectividad a la nube "
                    "para accionar la compuerta mecánica (**58.43 ms** promedio en `fast_hybrid`)."
                )
            with st.container(border=True):
                st.markdown("#### 4. Telemetría IoT y Logística Sostenible")
                st.write(
                    "Supervisa el llenado con ultrasonido **HC-SR04 (GPIO 23/24)** y publica JSON estructurado por "
                    "**MQTT** para priorizar rutas de recolección al alcanzar el 80% de capacidad."
                )

        st.markdown("### 🧭 Guía Tutorial: Cómo Funciona el Sistema Paso a Paso")
        t1, t2, t3, t4 = st.columns(4)
        with t1:
            with st.container(border=True):
                st.markdown("**Paso 01 · Captura Óptica**")
                st.caption("Recibe video desde cámara USB/CSI, celular (VDO.Ninja/OBS) o imágenes web, filtrando personas y fondo.")
        with t2:
            with st.container(border=True):
                st.markdown("**Paso 02 · YOLOv8 + AR Neón**")
                st.caption("Localiza objetos, extrae la silueta GrabCut+Canny y clasifica el material con `best.pt` en 7 colores arcoíris.")
        with t3:
            with st.container(border=True):
                st.markdown("**Paso 03 · RPi GPIO 18 + Servo**")
                st.caption("El Gemelo Digital envía el ángulo PWM exacto (30°–175°) al ServoMotor y publica telemetría MQTT.")
        with t4:
            with st.container(border=True):
                st.markdown("**Paso 04 · HITL y Fine-Tune**")
                st.caption("Los objetos dudosos caen a HITL (0°). El operador corrige contorno y categoría y reentrena `best.pt`.")

    with tab_docs:
        st.markdown("### 📚 Listado Oficial de Archivos del Proyecto (Grupo 3)")
        f_col, s_col = st.columns([1.2, 1])
        categories = ["Todos", "Artículo Científico IEEE", "Productos Metacognitivos", "Póster y Exposición", "Datos y Benchmarks"]
        chosen_cat = f_col.selectbox("Filtrar por tipo de archivo", options=categories)
        query = s_col.text_input("Buscar entregable", placeholder="Ej. IEEE, Gemelo, Seguridad, Arquitectura...")

        filtered = [
            d for d in DELIVERABLES_CATALOG
            if (chosen_cat == "Todos" or d["category"] == chosen_cat)
            and (
                not query.strip()
                or query.lower() in d["title"].lower()
                or query.lower() in d["desc"].lower()
                or query.lower() in d["tag"].lower()
            )
        ]

        if not filtered:
            st.info("No hay archivos que coincidan con ese filtro.")
        else:
            for item in filtered:
                fpath = ENTREGABLES_DIR / item["file"]
                with st.container(border=True):
                    top_l, top_r = st.columns([3.2, 1.3], vertical_alignment="center")
                    with top_l:
                        st.markdown(f"**{item['title']}**  `{item['tag']}`")
                        st.caption(item["desc"])
                    with top_r:
                        if fpath.exists():
                            size_kb = fpath.stat().st_size / 1024.0
                            size_lbl = f"{size_kb / 1024.0:.2f} MB" if size_kb >= 1024 else f"{size_kb:.0f} KB"
                            st.download_button(
                                f"⬇ Descargar ({size_lbl})",
                                data=fpath.read_bytes(),
                                file_name=item["file"],
                                mime=item["mime"],
                                key=f"dl_{item['id']}",
                                width="stretch",
                            )
                            if item["mime"] == "application/pdf":
                                if st.button("👁️ Ver PDF aquí", key=f"prev_{item['id']}", width="stretch"):
                                    st.session_state.preview_pdf_id = item["id"]
                        else:
                            st.warning("Archivo no encontrado en docs/entregables.")

                    if st.session_state.get("preview_pdf_id") == item["id"] and fpath.exists():
                        if st.button("✕ Cerrar vista previa", key=f"close_prev_{item['id']}"):
                            st.session_state.preview_pdf_id = None
                            st.rerun()
                        _render_pdf_preview(fpath)

    with tab_results:
        st.markdown("### 📊 Resultados del Trabajo Completo y Evidencia Experimental")
        st.markdown(
            "| Dimensión | Fase 1 (Entregables 1–5) | Fase 2 Actual (`Neuro_Trash_YL`) |\n"
            "| :--- | :--- | :--- |\n"
            "| **Nodo Edge** | `ESP32-CAM` + PC auxiliar | **Raspberry Pi 4/5** (ARM64 + GPIO nativo) |\n"
            "| **Modelo IA** | `MobileNetV3` + PCA + k-NN (600 img) | **YOLOv8n / YOLOv8s-World + YOLOv8n-cls** (2,527 img, **92.74% Top-1**) |\n"
            "| **Segmentación** | Fondo liso controlado | **Silueta GrabCut + Canny + Máscara Neón AR** |\n"
            "| **Actuación e IoT** | Simulación teórica | **GPIO 18 (PWM 0°–175°), HC-SR04 (GPIO 23/24), MQTT JSON** |\n"
            "| **Aprendizaje** | Estático fuera de línea | **Bucle Web HITL + Fine-tune interactivo (`best.pt`)** |"
        )

        figs = [
            ("fig7_gemelo_digital.png", "Figura 7 · Gemelo Digital AR Neón + Lienzo HITL P1..Pn"),
            ("fig1_arquitectura_pipeline.png", "Figura 1 · Arquitectura AIoT en Cuatro Capas"),
            ("fig2_entrenamiento_confusion.png", "Figura 2 · Curvas de Entrenamiento y Matriz de Confusión (92.74% Top-1)"),
            ("fig3_latencia_por_material.png", "Figura 3 · Latencia End-to-End por Material (SLA < 180 ms)"),
            ("fig4_escenas_reales_latencia.png", "Figura 4 · Validación en Escenas Reales No Controladas"),
            ("entregable7_poster.png", "Póster Oficial ULACIT · Entregable 7 (Gemelo Digital)"),
        ]
        for fname, caption in figs:
            img_p = ASSETS_DIR / fname
            if img_p.exists():
                st.image(str(img_p), caption=caption, width="stretch")
