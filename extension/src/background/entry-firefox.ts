import { createFirefoxInlineBridge } from "./bridge-firefox";
import { initBackground } from "./index";

initBackground(createFirefoxInlineBridge());
