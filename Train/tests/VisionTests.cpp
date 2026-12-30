#include "VisionEncoder.h"
#include "VisionProjector.h"
#include "VisionFeatureCache.h"
#include "MultimodalModel.h"
#include "Tokenizer.h"

#include <nlohmann/json.hpp>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <numeric>

using namespace phenex::gpu;
namespace fs=std::filesystem;
void check(bool value,const char* message) { if (!value) throw std::runtime_error(message); }
void near(const Tensor& a,const Tensor& b,double r=2e-3,double t=2e-5) {
    check(a.shape()==b.shape(),"Formvergleich");
    check(mx::allclose(a,b,r,t,false,Device::cpu).item<bool>(),"Numerischer Vergleich fehlgeschlagen");
}
void projectorTest() {
    VisionProjector projector(6,8,12,Device::gpu);
    auto x=normal({2,3,6},.1f,Device::gpu), gradient=normal({2,3,8},.1f,Device::gpu);
    projector.zeroGrad(); projector.forward(x); auto dx=projector.backward(gradient);
    mx::eval(dx);
    auto evaluate=[&](const Tensor& input) { return mx::sum(projector.forward(input)*gradient).item<float>(); };
    auto numerical=[&](Tensor& input,std::size_t index) {
        Tensor saved=input;
        auto flat=mx::reshape(input,{-1});
        auto change=mx::zeros_like(flat);
        change=mx::put_along_axis(change,Tensor({static_cast<int>(index)},mx::int32),Tensor({.001f}),0);
        input=mx::reshape(flat+change,saved.shape()); auto upper=evaluate(x);
        input=mx::reshape(flat-change,saved.shape()); auto lower=evaluate(x);
        input=saved; return (upper-lower)/.002f;
    };
    for (auto* p:projector.parameters()) {
        auto analytic=mx::reshape(p->gradient,{-1});
        auto i=mx::argmax(mx::abs(analytic)).item<std::uint32_t>();
        float expected=mx::take(analytic,static_cast<int>(i),0).item<float>();
        float actual=numerical(p->value,i);
        check(std::abs(expected-actual)<.002f,"Projector-Parametergradient");
    }
    auto saved=x;
    x=saved+mx::reshape(mx::astype(mx::arange(static_cast<int>(saved.size()))==Tensor(0),mx::float32),saved.shape())*Tensor(.001f);
    float up=evaluate(x);
    x=saved-mx::reshape(mx::astype(mx::arange(static_cast<int>(saved.size()))==Tensor(0),mx::float32),saved.shape())*Tensor(.001f);
    float down=evaluate(x); x=saved;
    check(std::abs(dx.data<float>()[0]-(up-down)/.002f)<.002f,"Projector-Eingangsgradient");
    std::cout<<"PASS Projector: numerische Parameter- und Eingangsgradienten\n";
}
void prefixTest() {
    LanguageModel language(256,8,24,16,Device::gpu,2,2);
    auto prefixIds=Tensor({1,2},{1,2},mx::int32);
    auto embedding=language.parameters().front()->value;
    auto prefix=mx::take(embedding,prefixIds,0);
    auto expected=language.forwardBatch({{1,2,3,4}});
    auto actual=language.forwardWithPrefix({{3,4}},prefix);
    near(expected,actual,1e-5,1e-5);
    auto grad=normal(actual.shape(),.01f,Device::gpu);
    language.zeroGrad();
    auto dx=language.backwardWithPrefix(grad);
    mx::eval(dx);
    Tensor shift=mx::zeros_like(prefix);
    auto flat=mx::reshape(shift,{-1});
    flat=mx::put_along_axis(flat,Tensor({0},mx::int32),Tensor({.0002f}),0);
    shift=mx::reshape(flat,prefix.shape());
    float up=mx::sum(language.forwardWithPrefix({{3,4}},prefix+shift)*grad).item<float>();
    float down=mx::sum(language.forwardWithPrefix({{3,4}},prefix-shift)*grad).item<float>();
    float numerical=(up-down)/.0004f, analytic=dx.data<float>()[0];
    std::cout << "Prefixgradient analytisch=" << analytic << " numerisch=" << numerical << '\n';
    check(std::abs(analytic-numerical)<.006f+.025f*std::abs(numerical),"Bildprefix-Gradient");
    std::cout<<"PASS Bildprefix entspricht Token-Embeddings; Rueckgradient numerisch korrekt\n";
}
void modelTest(const fs::path& folder) {
    Tokenizer tokenizer;
    auto image=folder/"dummy.png"; std::ofstream(image)<<"placeholder";
    { std::ofstream out(folder/"train.jsonl");
      out<<nlohmann::json{{"image","dummy.png"},{"question","Farbe?"},{"answer","rot"}}.dump()<<'\n';
      out<<nlohmann::json{{"image","dummy.png"},{"caption","blau"}}.dump()<<'\n'; }
    MultimodalDataset data(folder/"train.jsonl",tokenizer,100);
    check(data.size()==2,"Bilddataset laden");
    const auto& example=data.get(0);
    auto question=tokenizer.encode(MultimodalDataset::prompt("Farbe?"));
    check(example.lossMask[question.size()-2]==0 && example.lossMask[question.size()-1]==1,"Antwort-Maske beginnt korrekt");
    LanguageModel language(256,8,24,128,Device::gpu,1,2);
    language.bindTokenizer(tokenizer);
    MultimodalModel model(language,6,12,true);
    auto features=normal({1,2,6},.1f,Device::gpu);
    AdamW optimizer(.003);
    std::vector<const MultimodalExample*> examples{&example};
    float before=model.evaluateFeatures(features,examples);
    auto secondFeatures=features*Tensor(2.0f);
    auto firstCount=std::accumulate(example.lossMask.begin(),example.lossMask.end(),0.0f);
    auto secondCount=std::accumulate(data.get(1).lossMask.begin(),data.get(1).lossMask.end(),0.0f);
    float secondLoss=model.evaluateFeatures(secondFeatures,{&data.get(1)});
    float batchLoss=model.evaluateFeatures(mx::concatenate({features,secondFeatures},0),{&example,&data.get(1)});
    check(std::abs(batchLoss-(before*firstCount+secondLoss*secondCount)/(firstCount+secondCount))<1e-5,"Padding im Bildbatch beeinflusst den Loss");
    auto changed=example;
    changed.targets[0]=(changed.targets[0]+37)%256;
    check(std::abs(model.evaluateFeatures(features,{&changed})-before)<1e-6,"Fragetokens beeinflussen den Loss");
    for (int i=0;i<80;++i) model.trainFeatures(features,examples,optimizer);
    float after=model.evaluateFeatures(features,examples);
    check(after<before*.7,"Bildmodell lernt nicht");
    model.save(folder/"saved",optimizer,"test-encoder");
    auto outputBefore=model.generateFeatures(features,tokenizer,"Farbe?",5,0);
    LanguageModel restored(256,8,24,128,Device::gpu,1,2); restored.bindTokenizer(tokenizer);
    MultimodalModel loaded(restored,6,12,true); AdamW restoredOptimizer;
    loaded.load(folder/"saved",&restoredOptimizer,"test-encoder");
    check(restoredOptimizer.metadata()==optimizer.metadata(),"Bild-AdamW-Fortsetzung");
    check(loaded.generateFeatures(features,tokenizer,"Farbe?",5,0)==outputBefore,"Bildgenerierung nach Laden");
    near(Tensor(loaded.evaluateFeatures(features,examples)),Tensor(after),1e-5,1e-5);
    model.trainFeatures(features,examples,optimizer); loaded.trainFeatures(features,examples,restoredOptimizer);
    near(Tensor(model.evaluateFeatures(features,examples)),Tensor(loaded.evaluateFeatures(features,examples)),1e-5,1e-5);
    auto frozenValues=language.parameters().front()->value;
    MultimodalModel frozen(language,6,12,false); AdamW projectorOptimizer(.001);
    frozen.trainFeatures(features,examples,projectorOptimizer);
    near(frozenValues,language.parameters().front()->value,0,0);
    language.save((folder/"fixture-model.safetensors").string());
    tokenizer.save((folder/"fixture-tokenizer.txt").string());
    MultimodalModel phase(restored,6,12,false);
    phase.load(folder/"saved",nullptr,"test-encoder");
    AdamW fresh(.001);
    for (auto* p:phase.trainableParameters()) check(mx::all(p->m==Tensor(0.0f)).item<bool>(),"Frische Phase braucht neue AdamW-Momente");
    auto preserved=restored.parameters().front()->value;
    phase.trainFeatures(features,examples,fresh);
    near(preserved,restored.parameters().front()->value,0,0);
    std::cout<<"PASS Phasenwechsel ueber Bild-Checkpoint mit frischem AdamW\n";
    std::cout<<"PASS Antwortmaskierung, Lernen "<<before<<" -> "<<after<<", Checkpoints, Generierung und eingefrorenes LM\n";
}
int main(int argc,char** argv) {
    fs::path folder=fs::temp_directory_path()/("phenex-vision-tests-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try {
        fs::create_directories(folder); DeviceScope scope(Device::gpu); mx::random::seed(345);
        projectorTest(); prefixTest(); modelTest(folder);
        if (argc>1) {
            VisionEncoder encoder(argv[1],Device::gpu,ComputePrecision::BFloat16,true);
            auto input=argc>3 ? encoder.imageProcessor().process(argv[3]) : mx::zeros({1,224,224,3},mx::float32,Device::gpu);
            auto result=encoder.forward(input); mx::eval(result);
            check(result.shape()==mx::Shape{1,49,768} && finite(result),"Realer Encoder liefert ungueltige Features");
            if (argc>2) mx::save_safetensors(argv[2],{{"features",result},{"pixels",input}},{});
            std::cout<<"PASS echter vortrainierter GPU-Encoder: 49 x 768 Features\n";
            if (argc>3) {
                fs::copy_file(argv[3],folder/"cache-input.png",fs::copy_options::overwrite_existing);
                VisionFeatureCache cache(encoder,folder/"features",1,1024*1024);
                auto cached=cache.get(folder/"cache-input.png");
                near(cached,cache.get(folder/"cache-input.png"),0,0);
                VisionFeatureCache disk(encoder,folder/"features",0,1024*1024);
                near(cached,disk.get(folder/"cache-input.png"),0,0);
                auto old=fs::last_write_time(folder/"cache-input.png");
                fs::last_write_time(folder/"cache-input.png",old+std::chrono::seconds(1));
                (void)disk.get(folder/"cache-input.png");
                std::size_t files=0; for (const auto& entry:fs::directory_iterator(folder/"features"))
                    if (entry.path().extension()==".safetensors") ++files;
                check(files==2,"Geaenderte Bilder brauchen einen neuen Feature-Cache");
                std::cout<<"PASS RAM-/Disk-Cache und Invalidierung bei geaendertem Bild\n";
            }
        }
        if (argc>4) {
            fs::create_directories(argv[4]);
            fs::copy_file(folder/"fixture-model.safetensors",fs::path(argv[4])/"model.safetensors",fs::copy_options::overwrite_existing);
            fs::copy_file(folder/"fixture-tokenizer.txt",fs::path(argv[4])/"tokenizer.txt",fs::copy_options::overwrite_existing);
        }
        fs::remove_all(folder);
        std::cout<<"ALLE VISION-TESTS BESTANDEN"<<std::endl; return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<std::endl; return 1; }
}
