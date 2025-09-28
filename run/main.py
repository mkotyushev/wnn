from lightning.pytorch.cli import LightningCLI


class MyLightningCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.link_arguments("data.init_args.window", "model.init_args.window")


def main():
    MyLightningCLI(save_config_kwargs={"overwrite": True})


if __name__ == "__main__":
    main()
