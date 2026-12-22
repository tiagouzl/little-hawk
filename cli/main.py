"""
cli/main.py — CLI principal com subcomandos
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Adicionar diretório raiz ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import BANNER, BOLD, CYAN, GREEN, RED, RESET, YELLOW
from runtime.tokenizer import BPETokenizer, CORPUS
from engine import MultiLayerEngine, get_engine, is_onnx_enabled
from runtime.inference import LittleHawkInference, SamplingConfig, ConsoleTelemetry
from utils.config import DEFAULT_MODEL_CONFIG, DEFAULT_INFERENCE_CONFIG, load_config_from_env
from utils.helpers import validate_weights_file


def setup_argparse():
    """Configura parser principal com subcomandos"""
    parser = argparse.ArgumentParser(
        description="Little Hawk CLI v2 — multi-layer Atenção + MLP SwiGLU",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  # Modo demo
  python -m cli.main infer --prompt "hello world"

  # Com pesos
  python -m cli.main transplant --model smollm-135m --layers 4
  python -m cli.main infer --weights little_hawk_weights.npz --prompt "attention is all you need"

  # API
  python -m cli.main api --weights little_hawk_weights.npz
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Comandos disponíveis")

    # Subcomando infer
    infer_parser = subparsers.add_parser("infer", help="Executa inferência")
    infer_parser.add_argument("--weights", type=str, help="Caminho para arquivo .npz")
    infer_parser.add_argument("--prompt", type=str, required=True, help="Texto de entrada")
    infer_parser.add_argument("--max-tokens", type=int, default=DEFAULT_INFERENCE_CONFIG["max_tokens"])
    infer_parser.add_argument("--temperature", type=float, default=DEFAULT_INFERENCE_CONFIG["temperature"])
    infer_parser.add_argument("--top-k", type=int, default=DEFAULT_INFERENCE_CONFIG["top_k"])
    infer_parser.add_argument("--top-p", type=float, default=DEFAULT_INFERENCE_CONFIG["top_p"])
    infer_parser.add_argument("--rep-penalty", type=float, default=DEFAULT_INFERENCE_CONFIG["rep_penalty"])
    infer_parser.add_argument(
        "--min-p",
        type=float,
        default=DEFAULT_INFERENCE_CONFIG.get("min_p", 0.0),
        help="Min-P sampling (0 desativa; 0.05-0.1 estabiliza gerações longas)",
    )
    infer_parser.add_argument(
        "--eviction",
        type=str,
        default=os.getenv("LITTLE_HAWK_EVICTION", "fifo"),
        choices=["fifo", "nexus", "nexus-salience"],
        help="Política de evicção: fifo (StreamingLLM), nexus (top-k + sorteio uniforme) ou nexus-salience (nexus + piso de surpresa na chegada)",
    )
    infer_parser.add_argument("--no-panel", action="store_true", help="Sem painel de telemetria")
    infer_parser.add_argument(
        "--speculative",
        type=int,
        default=0,
        metavar="K",
        help="N-gram speculative decoding greedy com k rascunhos (0=off; FIFO only)",
    )

    # Subcomando chat (interativo)
    chat_parser = subparsers.add_parser("chat", help="Modo interativo / chat contínuo")
    chat_parser.add_argument("--weights", type=str, default=None, help="Caminho para arquivo .npz (omitir = demo)")
    chat_parser.add_argument("--max-tokens", type=int, default=DEFAULT_INFERENCE_CONFIG["max_tokens"])
    chat_parser.add_argument("--temperature", type=float, default=DEFAULT_INFERENCE_CONFIG["temperature"])
    chat_parser.add_argument("--top-k", type=int, default=DEFAULT_INFERENCE_CONFIG["top_k"])
    chat_parser.add_argument("--top-p", type=float, default=DEFAULT_INFERENCE_CONFIG["top_p"])
    chat_parser.add_argument("--rep-penalty", type=float, default=DEFAULT_INFERENCE_CONFIG["rep_penalty"])
    chat_parser.add_argument(
        "--min-p",
        type=float,
        default=DEFAULT_INFERENCE_CONFIG.get("min_p", 0.0),
        help="Min-P sampling (0 desativa; 0.05-0.1 estabiliza gerações longas)",
    )
    chat_parser.add_argument(
        "--eviction",
        type=str,
        default=os.getenv("LITTLE_HAWK_EVICTION", "fifo"),
        choices=["fifo", "nexus", "nexus-salience"],
        help="Política de evicção",
    )
    chat_parser.add_argument("--no-panel", action="store_true", help="Sem painel de telemetria")
    chat_parser.add_argument(
        "--speculative",
        type=int,
        default=0,
        metavar="K",
        help="N-gram speculative decoding greedy com k rascunhos (0=off; FIFO only)",
    )

    # Subcomando transplant
    transplant_parser = subparsers.add_parser("transplant", help="Transplanta pesos de modelo HF")
    transplant_parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["smollm-135m", "smollm2-135m", "smollm2-135m-instruct", "smollm2-360m", "smollm2-1.7b", "qwen2.5-0.5b"],
        help="Modelo a transplantar",
    )
    transplant_parser.add_argument("--layers", type=int, default=4, help="Número de camadas")
    transplant_parser.add_argument("--output", type=str, default=None, help="Arquivo .npz de saída")

    # Subcomando api
    api_parser = subparsers.add_parser("api", help="Inicia servidor API")
    api_parser.add_argument("--weights", type=str, help="Caminho para arquivo .npz")
    api_parser.add_argument("--host", type=str, default="0.0.0.0")
    api_parser.add_argument("--port", type=int, default=8000)

    return parser


def handle_infer(args):
    """Processa comando infer"""
    print(BANNER)

    eviction = getattr(args, "eviction", os.getenv("LITTLE_HAWK_EVICTION", "fifo"))
    if eviction == "nexus":
        print(f"  {CYAN}Evicção Nexus (top-k + sorteio uniforme) ativa — trilha D{RESET}")
    tok, engine = build_tokenizer_and_engine(args.weights, eviction=eviction)
    hawk = LittleHawkInference(tokenizer=tok, engine=engine)

    cfg = SamplingConfig(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        rep_penalty=args.rep_penalty,
        min_p=getattr(args, "min_p", 0.0),
    )
    telemetry = ConsoleTelemetry() if not args.no_panel else None
    spec_k = getattr(args, "speculative", 0)
    if args.no_panel:
        # Sem painel: imprime apenas os tokens decodificados
        parts = []
        hawk.generate(
            args.prompt,
            sampling_config=cfg,
            on_token=lambda text, step, stats: parts.append(text),
            panel=False,
            speculative_k=spec_k,
        )
        print("".join(parts))
    else:
        hawk.generate(
            args.prompt, sampling_config=cfg, telemetry=telemetry, speculative_k=spec_k
        )


def handle_chat(args):
    """Chat com histórico e template nativo do checkpoint Instruct."""
    print(BANNER)
    print(f"  {CYAN}Modo Interativo iniciado. Digite 'sair', 'exit' ou 'quit' para encerrar.{RESET}\n")

    eviction = getattr(args, "eviction", os.getenv("LITTLE_HAWK_EVICTION", "fifo"))
    tok, engine = build_tokenizer_and_engine(args.weights, eviction=eviction)
    hawk = LittleHawkInference(tokenizer=tok, engine=engine)

    if not getattr(tok, "chat_template", None):
        print(
            f"{YELLOW}Este checkpoint não possui template de conversa Instruct. "
            "O modelo-base é apenas completador de texto. Gere SmolLM2-135M-Instruct "
            "e informe o arquivo de pesos correspondente.{RESET}"
        )
        return

    cfg = SamplingConfig(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        rep_penalty=args.rep_penalty,
        min_p=getattr(args, "min_p", 0.0),
    )
    messages = []
    system_prompt = (
        "Você é um assistente útil, claro e honesto. Responda em português brasileiro. "
        "Seja conciso e preciso. Se não souber, diga que não sabe. Não invente informações."
    )

    while True:
        try:
            user_text = input(f"\n{BOLD}{GREEN}Você > {RESET}").strip()
            if not user_text:
                continue
            if user_text.lower() in ("sair", "exit", "quit", "q"):
                print(f"{YELLOW}Encerrando sessão interativa.{RESET}")
                break

            messages.append(("user", user_text))
            # Seis mensagens recentes, além da instrução fixa, limitam o custo do prefill.
            recent = messages[-6:]
            parts = [f"<|im_start|>system\n{system_prompt}<|im_end|>\n"]
            parts.extend(
                f"<|im_start|>{role}\n{content}<|im_end|>\n"
                for role, content in recent
            )
            parts.append("<|im_start|>assistant\n")
            chat_prompt = "".join(parts)

            print(f"{BOLD}{CYAN}Little Hawk > {RESET}", end="", flush=True)
            response_parts = []

            def emit(chunk, step, stats, parts=response_parts):
                parts.append(chunk)
                print(chunk, end="", flush=True)

            hawk.generate(
                chat_prompt,
                sampling_config=cfg,
                on_token=emit,
                panel=False,
                speculative_k=0,
            )
            print()
            messages.append(("assistant", "".join(response_parts).strip()))
        except (KeyboardInterrupt, EOFError):
            print(f"\n{YELLOW}Encerrando sessão interativa.{RESET}")
            break

def handle_transplant(args):
    """Processa comando transplant"""
    print(BANNER)
    print(f"  {GREEN}Transplantando modelo: {args.model}{RESET}")

    if args.model in ("smollm-135m", "smollm2-135m", "smollm2-135m-instruct", "smollm2-360m", "smollm2-1.7b"):
        from transplants.smollm import main as transplant_main

        output = getattr(args, "output", None)
        if output is None and args.model.endswith("-instruct"):
            output = "little_hawk_smollm2_135m_instruct_weights.npz"
        cmd = ["transplants/smollm.py", "--model", args.model, "--layers", str(args.layers)]
        if output:
            cmd.extend(["--output", output])
        transplant_main(cmd)
    elif args.model == "qwen2.5-0.5b":
        from transplants.qwen import main as transplant_qwen_main

        transplant_qwen_main(["transplants/qwen.py", "--layers", str(args.layers)])


def handle_api(args):
    """Processa comando api"""
    print(BANNER)
    print(f"  {GREEN}Iniciando API em {args.host}:{args.port}{RESET}")

    # Configurar ambiente
    if args.weights:
        os.environ["LITTLE_HAWK_WEIGHTS"] = args.weights

    # Importar e executar API
    from api import app
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


def build_tokenizer_and_engine(weights_path, eviction="fifo"):
    """Constrói tokenizer e engine baseado nos argumentos"""
    tok = BPETokenizer()

    if weights_path:
        valid, msg = validate_weights_file(weights_path)
        if not valid:
            print(f"  {RED}Erro: {msg}{RESET}")
            sys.exit(1)

        meta_path = weights_path.replace(".npz", "_meta.json")
        tok.load_donor_vocab(meta_path)

        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)

        if is_onnx_enabled():
            if eviction != "fifo":
                print(f"  {YELLOW}ONNX + evicção '{eviction}' ainda não suportado — usando FIFO{RESET}")
            else:
                print(f"  {CYAN}ONNX Runtime ativado (LITTLE_HAWK_ONNX=1) — 1.21× vs NumPy, loop 600 validado{RESET}")
            # Grafo ONNX é single-token FIFO — evicção explícita, sem fallback silencioso
            engine = get_engine(npz_path=weights_path, eviction="fifo")
        else:
            engine = get_engine(
                d_model=int(meta.get("d_model", DEFAULT_MODEL_CONFIG["d_model"])),
                n_heads=int(meta.get("n_heads", DEFAULT_MODEL_CONFIG["n_heads"])),
                n_layers=int(meta.get("n_layers", DEFAULT_MODEL_CONFIG["n_layers"])),
                sink_size=4,
                window_size=508,
                vocab_size=int(meta.get("vocab_size", DEFAULT_MODEL_CONFIG["vocab_size"])),
                n_kv_heads=(
                    int(meta["n_kv_heads"]) if meta.get("n_kv_heads") is not None else None
                ),
                eviction=eviction,
                init_weights=False,
            )
        print(f"  {GREEN}✓ Carregando pesos...{RESET}")
        try:
            engine.load_weights(weights_path)
            # O tokenizer HF prevalece sobre metadados legados possivelmente incorretos.
            engine.bos_id = tok.bos_id
            engine.eos_id = tok.eos_id
        except ValueError as e:
            print(f"  {RED}✗ Pesos inválidos ou corrompidos:{RESET}\n{e}")
            sys.exit(1)
    else:
        print(f"  {YELLOW}Modo demo (pesos aleatórios){RESET}")
        tok.train(CORPUS, vocab_size=DEFAULT_MODEL_CONFIG["vocab_size"], verbose=True)
        engine = get_engine(**{**DEFAULT_MODEL_CONFIG, "eviction": eviction})

    return tok, engine


def main():
    """Função principal"""
    parser = setup_argparse()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    # Carregar configurações do ambiente
    env_config = load_config_from_env()
    if env_config:
        print(f"  {GREEN}Configurações do ambiente carregadas{RESET}")

    # Executar subcomando
    if args.command == "infer":
        handle_infer(args)
    elif args.command == "chat":
        handle_chat(args)
    elif args.command == "transplant":
        handle_transplant(args)
    elif args.command == "api":
        handle_api(args)


if __name__ == "__main__":
    main()
