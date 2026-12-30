#include "Trainer.h"
#include "TrainingControl.h"
#include "LanguageModel.h"
#include "Dataset.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace phenex::gpu;
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
int main() {
    try {
        std::filesystem::path root = "/private/tmp/phenex-mixed-unit";
        std::filesystem::create_directories(root);
        auto write = [&](const char* name, char value, int bytes) {
            std::ofstream out(root/name); out << std::string(bytes, value);
        };
        write("language.txt", 'A', 193);
        write("code.txt", 'B', 129);
        write("language-val.txt", 'C', 33);
        write("code-val.txt", 'D', 25);
        {std::ofstream out(root/"control");out<<"version=1\nmode=full\nactivity=100\npaused=0\nstop=0\nonly_ac=0\nchat_busy=0\n";}
        Dataset a((root/"language.txt").string(),8), b((root/"code.txt").string(),8,73);
        Dataset av((root/"language-val.txt").string(),8), bv((root/"code-val.txt").string(),8);
        Dataset expectedA((root/"language.txt").string(),8), expectedB((root/"code.txt").string(),8,73);
        DeviceScope scope(Device::gpu);
        mx::random::seed(43);
        LanguageModel model(256,8,24,8,Device::gpu,2,2);
        AdamW optimizer(.0001);
        Trainer trainer(model,a,av,optimizer,7);
        bool invalid=false;
        try { trainer.mixWith(b,bv,100); } catch (const std::invalid_argument&) { invalid=true; }
        require(invalid,"Invalid ratio accepted");
        trainer.mixWith(b,bv,30);
        auto batchA=av.validationBatch(0,av.size()), batchB=bv.validationBatch(0,bv.size());
        auto lossA=model.evaluateBatch(batchA.inputs,batchA.targets);
        auto lossB=model.evaluateBatch(batchB.inputs,batchB.targets);
        require(std::abs(trainer.validate()-(.7*lossA+.3*lossB))<1e-5,"Weighted validation incorrect");
        TrainingControl control(root/"control",root/"status");
        trainer.fitBackground(control,(root/"latest.safetensors").string(),(root/"best.safetensors").string(),"mixed-unit",{},1,0);
        expectedA.randomBatch(28);
        expectedB.randomBatch(12);
        require(a.randomState()==expectedA.randomState(),"Primary sample count incorrect");
        require(b.randomState()==expectedB.randomState(),"Code sample count incorrect");
        auto saved=mx::load_safetensors((root/"latest.safetensors").string(),Device::cpu).second;
        require(saved.at("background/extraRandom")==b.randomState(),"Secondary RNG missing");
        require(saved.at("background/extraPercent")=="30","Mix ratio missing");
        require(optimizer.stepCount()==6,"Incorrect number of optimizer updates");
        Trainer wrong(model,a,av,optimizer,7);
        wrong.mixWith(b,bv,40);
        invalid=false;
        try {wrong.fitBackground(control,(root/"unused.safetensors").string(),(root/"unused-best.safetensors").string(),"mixed-unit",saved,1,0);}
        catch(const std::runtime_error&){invalid=true;}
        require(invalid,"Changed ratio accepted on resume");
        std::cout << "PASS weighted validation, both sources, exact sample counts, RNG checkpoints, incompatible resume rejected\n";
        return 0;
    } catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
