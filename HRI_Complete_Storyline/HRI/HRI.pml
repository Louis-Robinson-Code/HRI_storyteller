<?xml version="1.0" encoding="UTF-8" ?>
<Package name="HRI" format_version="5">
    <Manifest src="manifest.xml" />
    <BehaviorDescriptions>
        <BehaviorDescription name="behavior" src="behavior_1" xar="behavior.xar" />
    </BehaviorDescriptions>
    <Dialogs>
        <Dialog name="ExampleDialog" src="behavior_1/ExampleDialog/ExampleDialog.dlg" />
    </Dialogs>
    <Resources>
        <File name="surprise3" src="behavior_1/surprise3.ogg" />
        <File name="camera1" src="behavior_1/camera1.ogg" />
        <File name="mikhael-landscape-paisaje" src="behavior_1/sounds/mikhael-landscape-paisaje.ogg" />
        <File name="SMALL_CROWD_APPLAUSE-Yannick_Lemieux-1268806408" src="behavior_1/clapping/SMALL_CROWD_APPLAUSE-Yannick_Lemieux-1268806408.mp3" />
        <File name="highwayToHell_mix" src="behavior_1/highwayToHell_mix.ogg" />
        <File name="epicsax" src="behavior_1/epicsax.ogg" />
        <File name="heavyMetal1" src="behavior_1/heavyMetal1.ogg" />
    </Resources>
    <Topics>
        <Topic name="ExampleDialog_enu" src="behavior_1/ExampleDialog/ExampleDialog_enu.top" topicName="ExampleDialog" language="en_US" nuance="enu" />
    </Topics>
    <IgnoredPaths />
    <Translations auto-fill="en_US">
        <Translation name="translation_en_US" src="translations/translation_en_US.ts" language="en_US" />
    </Translations>
</Package>
