import { createChromeOffscreenBridge } from "./bridge-chrome";
import { initBackground } from "./index";

initBackground(createChromeOffscreenBridge());
